import os

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

import copy

import numpy as np
import torch
import torch.optim as optim
from torchvision.utils import save_image
from tqdm import tqdm

from functions import get_data_loader
from loss import (cosine_diff, get_fooling_rate, get_gauss_prior, get_jigsaw, get_perlin_prior,
                  get_rate_of_saturation, kd_loss, l2_layer_loss, l2_layer_loss_weight)
from semantic_aug import (random_crop_and_resize, rotate_fill_prior, rotate_fill_prior_dual,
                          scaling_transform, scaling_transform_dual, shuffle_only, shuffle_only_dual)
from strategy import (curriculum_strategy_gauss, curriculum_strategy_gauss_resnet152,
                      curriculum_strategy_jigsaw, curriculum_strategy_jigsaw_resnet152,
                      curriculum_strategy_perlin, curriculum_strategy_perlin_resnet152)

debug = False

PRIOR_NAMES = ('gauss', 'jigsaw', 'perlin')

# Models that use the slower curriculum without prior_batch doubling
_SLOW_CURRICULUM_MODELS = ('resnet152', 'efficientnet_b2', 'regnet_y_8gf', 'vgg16')

_CURRICULUM_STRATEGIES = {
    'gauss': (curriculum_strategy_gauss, curriculum_strategy_gauss_resnet152),
    'jigsaw': (curriculum_strategy_jigsaw, curriculum_strategy_jigsaw_resnet152),
    'perlin': (curriculum_strategy_perlin, curriculum_strategy_perlin_resnet152),
}


# ---------------------------------------------------------------------------
# Single-prior curriculum schedules (from the HPSR-UAP baseline)
# ---------------------------------------------------------------------------
def _single_prior_gauss(iter_num, args):
    if iter_num in (1600, 2400, 3200):
        args.prior_batch *= 2
    if iter_num % args.gauss_t0 == 0 and args.std < 127:
        args.std += args.gauss_gamma
    if args.std > 127:
        args.std = 127
    return args


def _single_prior_jigsaw(iter_num, args):
    if iter_num in (1600, 3200):
        args.prior_batch *= 2
    interval = 200 if iter_num < 1000 else 400
    if iter_num % interval == 0:
        args.fre += 1
    return args


def _single_prior_jigsaw_resnet152(iter_num, args):
    if iter_num in (1600, 3200):
        args.prior_batch *= 2
    interval = 200 if iter_num < 1000 else 400
    if iter_num % interval == 0:
        args.fre += 1
    return args


def _single_prior_jigsaw_googlenet(iter_num, args):
    if iter_num in (1600, 2400, 3200):
        args.prior_batch *= 2
    if iter_num <= 1200:
        if iter_num % 400 == 0:
            args.fre += 1
    if 1200 < iter_num <= 3000:
        if iter_num % 600 == 0:
            args.fre += 1
    return args


def _single_prior_perlin(iter_num, args):
    if iter_num in (1600, 2400, 3200):
        args.prior_batch *= 2
    if hasattr(args, 'perlin_scale'):
        if iter_num % args.gauss_t0 == 0 and args.perlin_scale > 10:
            args.perlin_scale -= args.gauss_gamma
        if args.perlin_scale < 10:
            args.perlin_scale = 10
    else:
        args.perlin_scale = 120
    return args


def compute_prior_weights(
        ac_gauss,
        ac_jigsaw,
        ac_perlin,
        ac_gauss_near=None,
        ac_jigsaw_near=None,
        ac_perlin_near=None,
        alpha=1,
):
    """
    Compute dynamic weights for the three priors (gauss / jigsaw / perlin)
    from their activation differences.

    Args:
        ac_gauss, ac_jigsaw, ac_perlin:
            activation differences of the three priors (Tensor or float)
        ac_gauss_near, ac_jigsaw_near, ac_perlin_near:
            activation differences of the "near" branch (optional)
        alpha (float):
            prior-weighting exponent (paper alpha); larger values favor
            "medium-difficulty" priors

    Returns:
        weights (dict): current weights of the three priors
        weights_near (dict or None): weights of the near branch (if near inputs given)
    """

    def safe_item(x):
        if isinstance(x, torch.Tensor):
            return x.mean().item()
        return float(x)

    def weights_from_diffs(diffs):
        ac_list = torch.tensor([safe_item(d) for d in diffs], dtype=torch.float32)
        mean = ac_list.mean()
        norm_diff = (ac_list - mean).abs().clamp(min=1e-12)
        score = (1.0 / norm_diff) ** alpha
        weights_tensor = score / score.sum()
        return {name: weights_tensor[i].item() for i, name in enumerate(PRIOR_NAMES)}

    weights = weights_from_diffs((ac_gauss, ac_jigsaw, ac_perlin))
    print(f"weights: {weights}")

    weights_near = None
    if ac_gauss_near is not None:
        weights_near = weights_from_diffs((ac_gauss_near, ac_jigsaw_near, ac_perlin_near))

    return weights, weights_near


def save_diverse_deltas(diverse_deltas, model_name, prior, iter_num, save_dir="results/diverse_deltas"):
    os.makedirs(save_dir, exist_ok=True)

    delta_norm = diverse_deltas[0].clone()

    # Normalize per channel to [0, 1] to avoid gray-looking images
    for c in range(delta_norm.size(0)):
        channel = delta_norm[c]
        c_min, c_max = channel.min(), channel.max()
        delta_norm[c] = (channel - c_min) / (c_max - c_min + 1e-8)

    save_path = os.path.join(save_dir, f"{model_name}_uap_{prior}_{iter_num}.png")
    save_image(delta_norm, save_path)

    print(f"Saved {model_name}_uap_{prior}_{iter_num}.png to {save_dir}")


def apply_input_transform(semantic_delta, semantic_priors_kd, semantic_delta_near, args, random_batch, device):
    for j in range(semantic_delta.size(0)):
        prob = torch.rand(1)
        if prob.item() < 1 / 3:
            # Rotation with fill
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = rotate_fill_prior(
                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j], args, random_batch, device)
        elif prob.item() < 2 / 3:
            # Scaling transform
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = scaling_transform(
                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j], args, device)
        else:
            # Block shuffling
            semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j] = shuffle_only(
                semantic_delta[j], semantic_priors_kd[j], semantic_delta_near[j],
                num_block=args.shuffle_block)

    return semantic_delta, semantic_priors_kd, semantic_delta_near


def _apply_single_input_transform(semantic_delta, semantic_priors_kd, args, random_batch, device):
    """Two-input input transform for the single-prior path (no near branch)."""
    for j in range(semantic_delta.size(0)):
        prob = torch.rand(1)
        if prob.item() < 1 / 3:
            semantic_delta[j], semantic_priors_kd[j] = rotate_fill_prior_dual(
                semantic_delta[j], semantic_priors_kd[j], args, random_batch, device)
        elif prob.item() < 2 / 3:
            semantic_delta[j], semantic_priors_kd[j] = scaling_transform_dual(
                semantic_delta[j], semantic_priors_kd[j], args, device)
        else:
            semantic_delta[j], semantic_priors_kd[j] = shuffle_only_dual(
                semantic_delta[j], semantic_priors_kd[j], num_block=args.shuffle_block)

    return semantic_delta, semantic_priors_kd


def _apply_curriculum(kind, iter_num, surrogate_model, target_args):
    default_fn, slow_fn = _CURRICULUM_STRATEGIES[kind]
    fn = slow_fn if surrogate_model in _SLOW_CURRICULUM_MODELS else default_fn
    return fn(iter_num, target_args)


def _build_semantic_samples(model, prior_batch, deltas, deltas_near, args, device):
    """
    Build the semantic samples of one prior and measure its activation
    difference (KD loss) for the main and the neighboring perturbation.

    Returns a dict with:
        delta:  transformed prior + perturbation
        near:   transformed prior + neighboring perturbation
        kd:     transformed clean prior (KD teacher input)
        ac / ac_near: activation differences of delta / near
    """
    prior = prior_batch.detach().to(device)
    prior_expanded = prior.repeat(args.num_copies, 1, 1, 1)
    semantic_priors = (prior_expanded + deltas).to(device)
    for j in range(semantic_priors.size(0)):
        semantic_priors[j] = random_crop_and_resize(
            semantic_priors[j].unsqueeze(0),
            prior=prior_batch,
            scale_crop=(0.08, 1),
            ratio_crop=(3. / 4., 4. / 3.)
        ).squeeze(0)

    semantic_delta = semantic_priors.detach() + deltas
    semantic_delta_near = semantic_priors.detach() + deltas_near
    semantic_priors_kd = semantic_priors.detach()

    semantic_delta, semantic_priors_kd, semantic_delta_near = apply_input_transform(
        semantic_delta, semantic_priors_kd, semantic_delta_near, args, prior_batch, device)

    model.eval()
    with torch.no_grad():
        delta_logits = model(semantic_delta)
        kd_logits = model(semantic_priors_kd)
        near_logits = model(semantic_delta_near)
    ac = _diff_loss(delta_logits, kd_logits, args.temper, args.diff_metric)
    ac_near = _diff_loss(near_logits, kd_logits, args.temper, args.diff_metric)

    return {
        'delta': semantic_delta,
        'near': semantic_delta_near,
        'kd': semantic_priors_kd,
        'ac': ac,
        'ac_near': ac_near,
    }


def _diff_loss(student, teacher, T, metric):
    if metric == 'cosine':
        return cosine_diff(student, teacher, T)
    return kd_loss(student, teacher, T)


def _loss_for(model, x, kd_prior, args, num_copies, device, re_weight):
    if re_weight:
        return l2_layer_loss_weight(model, x, kd_prior, args, num_copies, device)
    return l2_layer_loss(model, x, args, device)


def _weighted_sum(losses, weights, suffix=''):
    return sum(losses[name + suffix] * weights[name] for name in PRIOR_NAMES)


def _hpsr_uap_hybrid(model, args, device):
    max_iter = 10000
    size = args.delta_size
    sat_threshold = 0.00001
    sat_prev = 0
    sat = 0
    sat_change = 0
    sat_min = 0.5
    sat_should_rescale = False
    num_copies = args.num_copies
    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0
    xi_min = -args.epsilon
    xi_max = args.epsilon
    iter_num = 0
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True
    best_uap = delta
    prev_grad = torch.zeros_like(delta)
    midstate_dir = os.path.join(args.output_dir, 'midstate')
    os.makedirs(midstate_dir, exist_ok=True)
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    # Per-prior argument copies so each curriculum evolves independently
    prior_args = {name: copy.deepcopy(args) for name in PRIOR_NAMES}
    model = model.to(device)
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1

        # Generate the three priors with their own curriculum schedules
        prior_args['gauss'] = _apply_curriculum('gauss', iter_num, args.surrogate_model, args)
        gauss_batch = get_gauss_prior(args=prior_args['gauss'])
        prior_args['jigsaw'] = _apply_curriculum('jigsaw', iter_num, args.surrogate_model, prior_args['jigsaw'])
        jigsaw_batch = get_jigsaw(delta, prior_args['jigsaw'], filter=True)
        prior_args['perlin'] = _apply_curriculum('perlin', iter_num, args.surrogate_model, prior_args['perlin'])
        perlin_batch = get_perlin_prior(args=prior_args['perlin'])

        if gauss_batch is not None and jigsaw_batch is not None and perlin_batch is not None:
            deltas = delta.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)
            delta_near = delta - args.gamma * prev_grad.sign()
            deltas_near = delta_near.repeat(num_copies * gauss_batch.size(0), 1, 1, 1)

            prior_batches = {'gauss': gauss_batch, 'jigsaw': jigsaw_batch, 'perlin': perlin_batch}

            if args.mode == 'serial':
                # Serial: process one prior at a time and release its intermediates.
                ac_vals = {}
                losses = {}
                for name in PRIOR_NAMES:
                    s = _build_semantic_samples(model, prior_batches[name], deltas, deltas_near,
                                                prior_args[name], device)
                    losses[name] = _loss_for(model, s['delta'], s['kd'], prior_args[name], num_copies, device, args.re_weight)
                    losses[name + '_near'] = _loss_for(model, s['near'], s['kd'], prior_args[name], num_copies, device, args.re_weight)
                    ac_vals[name] = s['ac']
                    ac_vals[name + '_near'] = s['ac_near']
                samples = None
            else:
                # Parallel: build all samples at once.
                samples = {name: _build_semantic_samples(model, prior_batches[name], deltas, deltas_near,
                                                         prior_args[name], device) for name in PRIOR_NAMES}
                losses = {}
                for name in PRIOR_NAMES:
                    s = samples[name]
                    losses[name] = _loss_for(model, s['delta'], s['kd'], prior_args[name], num_copies, device, args.re_weight)
                    losses[name + '_near'] = _loss_for(model, s['near'], s['kd'], prior_args[name], num_copies, device, args.re_weight)
                ac_vals = {name: samples[name]['ac'] for name in PRIOR_NAMES}
                ac_vals.update({name + '_near': samples[name]['ac_near'] for name in PRIOR_NAMES})

        weights, weights_near = compute_prior_weights(
            ac_vals['gauss'], ac_vals['jigsaw'], ac_vals['perlin'],
            ac_vals['gauss_near'], ac_vals['jigsaw_near'], ac_vals['perlin_near'],
            alpha=args.alpha,
        )

        model.zero_grad()
        loss = _weighted_sum(losses, weights)
        loss_near = _weighted_sum(losses, weights_near, suffix='_near')

        # Combine the main loss with the neighborhood regularization term
        loss_total = loss + args.lam * torch.norm((loss - loss_near), 2)
        print(f"loss_total = {loss_total.item():.6f}, loss = {loss.item():.6f}, loss_near = {loss_near.item():.6f}")
        loss_total.backward()
        prev_grad = delta.grad.clone().detach()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)
        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)
        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True
        if iter_num % 400 == 0:
            np.save(os.path.join(midstate_dir, f'{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{iter_num}.npy'),
                    delta.cpu().detach().numpy())
            print(f"[Checkpoint] Saved at iter {iter_num}")
        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            print("Checkpoint saved")
            print("\nGetting latest fooling rate...")
            save_diverse_deltas(deltas, args.surrogate_model, args.prior, iter_num,
                                save_dir=os.path.join(args.output_dir, 'diverse_deltas'))
            print("Diverse deltas saved")
            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            print(f"\nLatest fooling rate: {current_fooling_rate}")

            if current_fooling_rate > best_fooling_rate:
                print(f"Best fooling rate thus far: {current_fooling_rate}")
                best_fooling_rate = current_fooling_rate
                best_uap = delta
                print(f"Iter since last best: {iter_since_last_best}")
            else:
                iter_since_last_best += 1
                print(f"Iter since last best: {iter_since_last_best}")
            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            if iter_since_last_best < args.patience_interval - 1:
                with torch.no_grad():
                    delta.data = delta.data / 2
            else:
                with torch.no_grad():
                    delta.data = delta.data * 0.8
            sat_should_rescale = False

    return best_uap


def _hpsr_uap_single_prior(model, args, device, prior):
    """Single-prior UAP training, following the HPSR-UAP baseline logic."""
    max_iter = 10000
    size = args.delta_size
    sat_threshold = 0.00001
    sat_prev = 0
    sat = 0
    sat_change = 0
    sat_min = 0.5
    sat_should_rescale = False
    num_copies = args.num_copies
    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0
    xi_min = -args.epsilon
    xi_max = args.epsilon
    iter_num = 0
    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True
    best_uap = delta
    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")
    optimizer = optim.Adam([delta], lr=args.uap_lr)
    midstate_dir = os.path.join(args.output_dir, 'midstate')
    os.makedirs(midstate_dir, exist_ok=True)
    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    model = model.to(device)
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1

        random_batch = None
        if prior == 'gauss':
            args = _single_prior_gauss(iter_num, args)
            random_batch = get_gauss_prior(args=args)
        elif prior == 'jigsaw':
            if args.surrogate_model == 'resnet152':
                args = _single_prior_jigsaw_resnet152(iter_num, args)
            elif args.surrogate_model in ('googlenet', 'inception_v3'):
                args = _single_prior_jigsaw_googlenet(iter_num, args)
            else:
                args = _single_prior_jigsaw(iter_num, args)
            random_batch = get_jigsaw(delta, args, filter=True)
        elif prior == 'perlin':
            args = _single_prior_perlin(iter_num, args)
            random_batch = get_perlin_prior(args=args)

        if random_batch is not None:
            example_prior = delta + random_batch.to(device)
        else:
            example_prior = delta

        semantic_priors = example_prior.repeat(num_copies, 1, 1, 1).to(device)
        for j in range(semantic_priors.size(0)):
            semantic_priors[j] = random_crop_and_resize(
                semantic_priors[j].unsqueeze(0),
                prior=random_batch,
                scale_crop=(0.08, 1),
                ratio_crop=(3. / 4., 4. / 3.)
            ).squeeze(0)

        semantic_delta = semantic_priors.detach() + delta.repeat(num_copies * args.prior_batch, 1, 1, 1)
        semantic_priors_kd = semantic_priors.detach()
        if args.input_transform:
            semantic_delta, semantic_priors_kd = _apply_single_input_transform(
                semantic_delta, semantic_priors_kd, args, random_batch, device)

        model.zero_grad()
        if not args.re_weight:
            loss = l2_layer_loss(model, semantic_delta, args, device)
        else:
            loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args, num_copies, device)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)
        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True
        if iter_num % 400 == 0:
            np.save(os.path.join(midstate_dir, f'{args.surrogate_model}_{args.prior}_checkpoint_delta_iter_{iter_num}.npy'),
                    delta.cpu().detach().numpy())
            print(f"[Checkpoint] Saved at iter {iter_num}")
        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            print("\nGetting latest fooling rate...")
            save_diverse_deltas(delta, args.surrogate_model, args.prior, iter_num,
                                save_dir=os.path.join(args.output_dir, 'diverse_deltas'))
            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            print(f"\nLatest fooling rate: {current_fooling_rate}")

            if current_fooling_rate > best_fooling_rate:
                print(f"Best fooling rate thus far: {current_fooling_rate}")
                best_fooling_rate = current_fooling_rate
                best_uap = delta
                print(f"Iter since last best: {iter_since_last_best}")
            else:
                iter_since_last_best += 1
                print(f"Iter since last best: {iter_since_last_best}")
            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            if iter_since_last_best < args.patience_interval - 1:
                with torch.no_grad():
                    delta.data = delta.data / 2
            else:
                with torch.no_grad():
                    delta.data = delta.data * 0.8
            sat_should_rescale = False

    return best_uap


def hpsr_uap(model, args, device, prior=False):
    """
    Dispatch to the hybrid or single-prior training path based on `prior`.
    """
    if prior == 'hybrid':
        return _hpsr_uap_hybrid(model, args, device)
    return _hpsr_uap_single_prior(model, args, device, prior)
