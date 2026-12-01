import math
import random

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF


def truncated_normal(mean=0.0, std=1.0, low=-2.0, high=2.0):
    while True:
        val = torch.normal(mean=torch.tensor(float(mean)), std=torch.tensor(float(std)))
        val_item = val.item()
        if low <= val_item <= high:
            return val_item


def _rotate_fill(x, angle, device, interpolation):
    """Rotate a tensor and fill the empty corners with the original pixels."""
    ori = x.clone().to(device)
    rotated = TF.rotate(x, angle, fill=0, interpolation=interpolation)
    mask = (rotated == 0).float()
    return rotated * (1 - mask) + ori * mask


def _sample_angle(args):
    return truncated_normal(mean=0.0, std=args.angle, low=-args.angle, high=args.angle)


def rotate_fill_prior(delta, semantic_kd, perturbed, args, random_batch, device='cpu',
                      interpolation=transforms.InterpolationMode.BILINEAR):
    angle = _sample_angle(args)
    return tuple(_rotate_fill(x, angle, device, interpolation)
                 for x in (delta, semantic_kd, perturbed))


def rotate_fill_prior_dual(delta, semantic_kd, args, random_batch, device='cpu',
                           interpolation=transforms.InterpolationMode.BILINEAR):
    """Two-input rotation with fill for the single-prior path."""
    angle = _sample_angle(args)
    return (_rotate_fill(delta, angle, device, interpolation),
            _rotate_fill(semantic_kd, angle, device, interpolation))


def _sample_scale_ratio(args, device):
    ratio = torch.empty(1).to(device)
    return ratio.uniform_(args.scale_t_low, args.scale_t_high).item()


def scaling_transform(delta, semantic_kd, perturbed, args, device):
    ratio = _sample_scale_ratio(args, device)
    return delta * ratio, semantic_kd * ratio, perturbed * ratio


def scaling_transform_dual(delta, semantic_kd, args, device):
    """Two-input scaling transform for the single-prior path."""
    ratio = _sample_scale_ratio(args, device)
    return delta * ratio, semantic_kd * ratio


def get_length(length, num_block):
    length = int(length)
    rand = np.random.uniform(size=num_block)
    rand_norm = np.round(rand * length / rand.sum()).astype(np.int32)
    rand_norm[rand_norm < 1] = 1
    rand_norm[rand_norm.argmax()] += length - rand_norm.sum()
    return tuple(rand_norm)


def _block_shuffle(x, width_length, height_length, width_perm, height_perm):
    """Shuffle the blocks of one tensor with a precomputed split/permutation."""
    x_split_w = torch.split(x, width_length, dim=2)
    strips = [torch.split(x_split_w[i], height_length, dim=1) for i in width_perm]
    shuffled = [torch.cat([strip[i] for i in height_perm], dim=1) for strip in strips]
    return torch.cat(shuffled, dim=2)


def _shuffle_params(h, w, num_block):
    width_length = get_length(w, num_block=num_block)
    height_length = get_length(h, num_block=num_block)
    width_perm = np.random.permutation(np.arange(num_block))
    height_perm = np.random.permutation(np.arange(num_block))
    return width_length, height_length, width_perm, height_perm


def shuffle_only(x, semantic_kd, perturbed, num_block):
    _, h, w = x.shape
    params = _shuffle_params(h, w, num_block)
    return tuple(_block_shuffle(t, *params) for t in (x, semantic_kd, perturbed))


def shuffle_only_dual(x, semantic_kd, num_block):
    """Two-input block shuffle for the single-prior path."""
    _, h, w = x.shape
    params = _shuffle_params(h, w, num_block)
    return _block_shuffle(x, *params), _block_shuffle(semantic_kd, *params)


def random_crop(X, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
    C, H, W = X.shape
    image_area = H * W

    for attempt in range(10):
        target_scale = random.uniform(scale[0], scale[1])
        target_ratio = random.uniform(ratio[0], ratio[1])

        target_area = image_area * target_scale
        target_width = int(round(math.sqrt(target_area * target_ratio)))
        target_height = int(round(math.sqrt(target_area / target_ratio)))

        if target_height <= H and target_width <= W:
            top = random.randint(0, H - target_height)
            left = random.randint(0, W - target_width)
            crop_x = X[:, top:top + target_height, left:left + target_width]
            return crop_x, target_height, target_width, top, left

    in_ratio = float(W) / float(H)
    if in_ratio < min(ratio):
        target_width = W
        target_height = int(round(W / min(ratio)))
    elif in_ratio > max(ratio):
        target_height = H
        target_width = int(round(H * max(ratio)))
    else:
        target_height = H
        target_width = W

    target_height = min(target_height, H)
    target_width = min(target_width, W)

    top = (H - target_height) // 2
    left = (W - target_width) // 2
    crop_x = X[:, top:top + target_height, left:left + target_width]
    return crop_x, target_height, target_width, top, left


def random_crop_and_resize(
        X,
        prior,
        scale_crop=(0.2, 1.0),
        ratio_crop=(3. / 4., 4. / 3.),
):
    B, C, H, W = X.shape
    original_size = (H, W)
    resized_images = []

    for i in range(B):
        image = X[i]
        crop_x, crop_h, crop_w, crop_top, crop_left = random_crop(
            image, scale=scale_crop, ratio=ratio_crop
        )
        resized_crop_x = transforms.Resize(original_size)(crop_x.unsqueeze(0)).squeeze(0)
        resized_images.append(resized_crop_x)

    resized_images = torch.stack(resized_images)

    return resized_images
