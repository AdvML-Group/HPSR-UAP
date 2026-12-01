import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage import filters
from skimage.morphology import disk
from torchvision.models.inception import InceptionOutputs
from tqdm import tqdm

from functions import img_preprocess, make_perlin_noise, make_some_noise_gauss, normalize, shuffle


def get_conv_layers(model):
    """
    Get all the convolution layers in the network.
    Returns: List of nn.Conv2d modules.
    """
    conv_layers = []

    def recurse(module):
        for _, child in module.named_children():
            if isinstance(child, nn.Conv2d):
                conv_layers.append(child)
            else:
                recurse(child)

    recurse(model)
    return conv_layers


def _record_conv_activations(model, x):
    """Forward x through the model, recording every conv layer's output."""
    activations = []

    def activation_recorder_hook(self, input, output):
        activations.append(output)
        return None

    handles = []
    for conv_layer in get_conv_layers(model):
        handles.append(conv_layer.register_forward_hook(activation_recorder_hook))

    model.eval()
    model.zero_grad()
    output = model(x)

    for handle in handles:
        handle.remove()

    return activations, output


def _conv_truncate(num_layers, args):
    truncate = int(num_layers * args.p_rate)
    if truncate <= 0 and args.p_rate != 0.0:
        truncate += 1
    return truncate


def _log_energy_loss(activations):
    """Negative sum of log squared L2 energy over the given activations."""
    return -sum(torch.log(torch.sum(torch.square(a)) / 2 + 1e-9) for a in activations)


def _kd_sample_weights(output_delta, output_semantic, T):
    """Inverse-sqrt KD weights, one per sample."""
    weights = kd_loss(output_delta, output_semantic, T=T)
    weights = 1 / weights
    weights = torch.sqrt(weights)
    return weights.squeeze(-1)


def l2_layer_loss(model, delta, args, device):
    """
    Compute the loss of TRM
    """
    activations, _ = _record_conv_activations(model, delta)

    if args.p_active:
        truncate = _conv_truncate(len(activations), args)
        p_activations = [torch.relu(activations[i]).reshape(-1) for i in range(truncate)]
        return _log_energy_loss(p_activations)

    activations = [torch.relu(a).to(device) for a in activations]
    return _log_energy_loss(activations)


def l2_layer_loss_weight(model, delta, semantic_prior, args, num_copies, device):
    """
    Compute the loss of TRM with KD-based sample reweighting
    """
    with torch.no_grad():
        output_semantic = model(semantic_prior)

    activations, output_delta = _record_conv_activations(model, delta)
    weights = _kd_sample_weights(output_delta, output_semantic, args.temper)

    if args.p_active:
        truncate = _conv_truncate(len(activations), args)
        batch = num_copies * args.prior_batch
        p_activations = []
        for i in range(truncate):
            ac_tensor = activations[i].reshape(batch, -1)
            weighted_activations = ac_tensor * weights.detach().view(batch, 1)
            p_activations.append(weighted_activations.view(-1))
        return _log_energy_loss(p_activations)

    activations = [torch.relu(a).to(device) for a in activations]
    return _log_energy_loss(activations)


def kd_loss(student, teacher, T):
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits
    log_s = torch.log_softmax(student / T, dim=-1)
    soft_t = torch.softmax(teacher / T, dim=-1)
    loss = F.kl_div(log_s, soft_t, reduction='none') * (T ** 2)
    loss = loss.sum(dim=-1, keepdim=True)
    return loss


def cosine_diff(student, teacher, T):
    if isinstance(teacher, InceptionOutputs):
        teacher = teacher.logits
    p_s = torch.softmax(student / T, dim=-1)
    p_t = torch.softmax(teacher / T, dim=-1)
    return 1 - F.cosine_similarity(p_s, p_t, dim=-1)


def get_fooling_rate(model, delta, data_loader, device):
    """
    Computes the fooling rate of the UAP on the dataset.
    """
    flipped = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Calculating Fooling Rate"):
            images, labels = batch
            images = images.to(device)

            outputs = model(normalize(images))
            _, predicted = torch.max(outputs.data, 1)

            adv_images = torch.add(delta, images).clamp(0, 1)
            adv_outputs = model(normalize(adv_images))

            _, adv_predicted = torch.max(adv_outputs.data, 1)

            total += images.size(0)
            flipped += (predicted != adv_predicted).sum().item()

    return flipped / total


def get_rate_of_saturation(delta, xi):
    """
    Returns the proportion of pixels in delta
    that have reached the max-norm limit xi
    """
    return np.sum(np.equal(np.abs(delta), xi)) / np.size(delta)


def _build_prior_batch(args, make_image):
    """Generate prior_batch images via make_image, preprocess and stack them."""
    batches = []
    for _ in range(args.prior_batch):
        im = make_image()
        prior = img_preprocess(im=im, size=args.delta_size, augment=True, model_name=args.surrogate_model)
        prior = np.moveaxis(prior, -1, 1) / 255
        batches.append(torch.Tensor(prior))
    return torch.cat(batches, dim=0)


def get_gauss_prior(args):
    """
    The Gaussian noise is used
    as range-prior to simulate the real image.
    """
    if args.prior not in ('gauss', 'hybrid'):
        return None
    return _build_prior_batch(args, lambda: make_some_noise_gauss(args.std, args.delta_size))


def get_perlin_prior(args):
    """
    Generate a batch of simulated images using Perlin noise.
    """
    if args.prior not in ('perlin', 'hybrid'):
        return None
    scale = args.perlin_scale if hasattr(args, 'perlin_scale') else 50
    return _build_prior_batch(args, lambda: make_perlin_noise(args.delta_size, args.delta_size, scale=scale))


def get_jigsaw(img, args, min=0, max=256, filter=False):
    img_shape = torch.zeros_like(img.cpu().detach()).squeeze(0)
    img_batch = torch.zeros_like(img.cpu().detach()).squeeze(0)

    for j in range(args.prior_batch):
        if args.surrogate_model == 'googlenet' or 'inception_v3':
            ximg = shuffle(img_shape, args.fre + 2, args.fre, min, max)
        else:
            ximg = shuffle(img_shape, args.fre, args.fre, min, max)

        if filter == True:
            ximg = ximg.numpy()
            for i in range(len(ximg)):
                ximg[i] = filters.median(ximg[i], disk(5))
            ximg = torch.Tensor(ximg)
        ximg = ximg.unsqueeze(0)
        ximg = ximg / 255
        if j == 0:
            img_batch = ximg
        else:
            img_batch = torch.cat([img_batch, ximg], dim=0)
    return img_batch
