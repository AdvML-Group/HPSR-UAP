"""Curriculum schedules for the hybrid range-prior training.

Each prior has a base schedule; the resnet152 variants are identical except
that they do not double prior_batch at iteration 2400.
"""


def _curriculum_gauss(iter_num, args, double_batch):
    if double_batch and iter_num == 2400:
        args.prior_batch *= 2

    if iter_num % args.gauss_t0 == 0 and args.std < 127:
        args.std = args.std + args.gauss_gamma

    if args.std > 127:
        args.std = 127

    return args


def _curriculum_perlin(iter_num, args, double_batch):
    if double_batch and iter_num == 2400:
        args.prior_batch *= 2

    if hasattr(args, 'perlin_scale'):
        if iter_num % args.gauss_t0 == 0 and args.perlin_scale > 10:
            args.perlin_scale -= args.gauss_gamma
        if args.perlin_scale < 10:
            args.perlin_scale = 10
    else:
        args.perlin_scale = 120  # default initialization

    return args


def _curriculum_jigsaw(iter_num, args, double_batch):
    if double_batch and iter_num == 2400:
        args.prior_batch *= 2

    interval = 200 if iter_num < 1000 else 400
    if iter_num % interval == 0:
        args.fre += 1

    return args


def curriculum_strategy_gauss(iter_num, args):
    return _curriculum_gauss(iter_num, args, double_batch=True)


def curriculum_strategy_perlin(iter_num, args):
    return _curriculum_perlin(iter_num, args, double_batch=True)


def curriculum_strategy_jigsaw(iter_num, args):
    return _curriculum_jigsaw(iter_num, args, double_batch=True)


def curriculum_strategy_gauss_resnet152(iter_num, args):
    return _curriculum_gauss(iter_num, args, double_batch=False)


def curriculum_strategy_perlin_resnet152(iter_num, args):
    return _curriculum_perlin(iter_num, args, double_batch=False)


def curriculum_strategy_jigsaw_resnet152(iter_num, args):
    return _curriculum_jigsaw(iter_num, args, double_batch=False)
