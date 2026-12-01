import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

from functions import get_data_loader, get_uap, prepare_for_model, validate_arguments
from HPSR_UAP import get_fooling_rate, hpsr_uap

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='./',
                        help='Imagenet data path')
    parser.add_argument('--surrogate_model', default='googlenet',
                        help='The substitute network eg. vgg19')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='The batch size to use for testing')
    parser.add_argument('--patience_interval', type=int, default=5,
                        help='The number of iterations to wait to verify convergence')
    parser.add_argument('--val_dataset_name', default='imagenet',choices=['imagenet'],
                        help='The dataset to be used as test')

    parser.add_argument('--p_active', action="store_true",
                        help='maximize the positive activation the conv layer')
    parser.add_argument('--p_rate', default=0.65, type=float,
                        help='positive proportion of conv layer used')
    
    
    parser.add_argument('--semantic_prior', action='store_true',
                        help='using pseudo-semantic prior')
    parser.add_argument('--input_transform', action='store_true',
                        help='using input transformation')
    
    
    parser.add_argument('--angle', default=6, type=float,
                        help='value of the angle')
    parser.add_argument('--scale_t_low', default=0.8, type=float,
                        help='minimum value of scaling factor')
    parser.add_argument('--scale_t_high', default=4, type=float,
                        help='maximum value of scaling factor')
    parser.add_argument('--shuffle_block', default=2, type=int,
                        help='the number of blocks for shuffling')
    parser.add_argument('--temper', default=0.7, type=float,
                        help='temperature parameter')
    parser.add_argument('--diff_metric', default='kl', choices=['kl', 'cosine'], type=str,
                        help='metric to measure activation difference: kl or cosine')
    parser.add_argument('--mode', default='parallel', choices=['parallel', 'serial'], type=str,
                        help='training mode: parallel (build all priors at once) or serial (one prior at a time, lower memory)')
    parser.add_argument('--num_copies', default=10, type=int,
                        help='the number of semantic samples')
    parser.add_argument('--re_weight', action="store_true",
                        help='chose sample rewighting')
    parser.add_argument('--additional_cnn', action="store_true",
                        help='chose additional_cnn models')



    parser.add_argument('--seed', default=126, type=int,
                        help='random seed')
    parser.add_argument('--epsilon', default=10/255, type=float,
                        help='the infinite norm limitation of UAP')
    parser.add_argument('--delta_size', default=224, type=int,
                        help='the size of delta')
    parser.add_argument('--uap_lr', default=0.1, type=float,
                        help='the learning rate of UAP')
    parser.add_argument('--device', default='cuda:0', type=str,
                        help='the GPU device to use')
    parser.add_argument('--prior', default='gauss',choices=['gauss','jigsaw','None','perlin','hybrid'], type=str,
                        help='the range prior of perturbations')
    parser.add_argument('--prior_batch', default=1, type=int,
                        help='the batch size of prior')
    parser.add_argument('--std', default=10, type=int,
                        help='initialize the standard deviation of gaussian noise')
    parser.add_argument('--fre', default=1, type=int,
                        help='initialize the frequency of jigsaw image')
    parser.add_argument('--uap_path', default=None, type=str,
                        help='the path of UAP')
    parser.add_argument('--gauss_weight',default=1, type=float,
                        help=('the weight of gaussian noise'))
    parser.add_argument('--softmax_temp',default=1, type=float,
                        help=('the temperature parameter of softmax'))
    parser.add_argument('--gauss_t0', default=400, type=int,
                        help='the threshold to adjust the increasing rate of standard deviation(gauss)')
    parser.add_argument('--gauss_gamma', default=10, type=int,
                        help='the step size(gauss)')
    parser.add_argument('--jigsaw_t0', default=600, type=int,
                        help='the threshold to adjust the increasing rate of standard deviation(jigsaw)')
    parser.add_argument('--jigsaw_gamma', default=1, type=int,
                        help='the step size(jigsaw)')
    parser.add_argument('--jigsaw_end_iter', default=4200, type=int,
                        help='the iterations which stop the increment of frequency(jigsaw)')
    parser.add_argument('--stage', default='First', choices=['First', 'Second','Third','Fourth','Fifth'], type=str,
                        help='the stage')
    parser.add_argument('--neighbor_step', default=0.1, type=float,
                        help='step size for updates along the neighboring perturbation')
    parser.add_argument('--alpha', default=1, type=float,
                        help='weighting factor to balance the main loss and the regularization term')
    parser.add_argument('--sharpness', default=1, type=float,
                        help='hyperparameter controlling the sharpness of adaptive weight allocation among prior groups')

    parser.add_argument('--torch_hub_dir', default='./TorchHub', type=str,
                        help='directory for torch hub pretrained weights')
    parser.add_argument('--uap_save_dir', default='./results/final', type=str,
                        help='directory to save the final UAP and evaluation log')
    parser.add_argument('--output_dir', default='./results', type=str,
                        help='base directory for intermediate artifacts (midstate, diverse_deltas, analysis)')

    args = parser.parse_args()
    torch.hub.set_dir(args.torch_hub_dir)
    validate_arguments(args.surrogate_model)
    if args.additional_cnn:
        target_models = [models.resnet50, models.densenet121, models.mobilenet_v3_large, models.inception_v3
                         ,models.efficientnet_b2, models.regnet_y_8gf]
    else:
        target_models = [models.alexnet, models.vgg16, models.vgg19, models.resnet152, models.googlenet]

    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = prepare_for_model(args, args.surrogate_model, device, initialize=True)

    uap = None
    filename, logname = None, None

    try:
        if args.uap_path is None:
            # Build the output file name and log name from the configured save dir
            os.makedirs(args.uap_save_dir, exist_ok=True)
            filename = os.path.join(
                args.uap_save_dir,
                f"HPSR_UAP_{args.temper}_{args.angle}_{args.num_copies}_{args.surrogate_model}"
                f"_dataset={args.val_dataset_name}_p_rate={args.p_rate}_seed={args.seed}"
                f"_prior={args.prior}_{args.sharpness}_{args.alpha}_{args.input_transform}"
                f"_diff={args.diff_metric}_mode={args.mode}")
            logname = filename + ".txt"
            print("start:", filename)

            # Craft the UAP; the KeyboardInterrupt handler below saves on interruption
            uap = hpsr_uap(model, args, device, prior=args.prior)
            print("saved on ", filename)
            np.save(filename, uap.cpu().detach().numpy())
            print(f'the UAP of surrogate model {args.surrogate_model} is crafted.')
        else:
            uap = get_uap(args.uap_path, device)
            logname = os.path.splitext(args.uap_path)[0] + '.txt'

        with open(logname, 'a') as log_file:
            for t in target_models:
                loader = get_data_loader(args.val_dataset_name, args.data_path,
                                         surrogate_model=t.__name__, batch_size=args.batch_size,
                                         shuffle=True, analyze=True)
                noise = uap
                if 'inception' in t.__name__:
                    # Inception-v3: 299 × 299
                    if uap.shape[-1] != 299:
                        noise = F.interpolate(uap, (299, 299))

                elif 'efficientnet_b2' in t.__name__:
                    # EfficientNet-B2: 260 × 260
                    if uap.shape[-1] != 260:
                        noise = F.interpolate(uap, (260, 260))

                else:
                    # Other models use 224 x 224 by default
                    if uap.shape[-1] == 299:
                        noise = uap[..., 37:261, 37:261]  # 299 → 224
                    elif uap.shape[-1] == 260:
                        noise = uap[..., 18:242, 18:242]  # 260 → 224
                    else:
                        noise = uap

                target_model = t(pretrained=True).to(device)
                target_model.eval()
                final_fooling_rate = get_fooling_rate(target_model, torch.clamp(noise, -args.epsilon, args.epsilon),
                                                      loader, device)
                print(f'the FR of UAP ({args.surrogate_model}) on ({t.__name__}) is {final_fooling_rate * 100:.2f}%')
                log_file.write(f'the FR of UAP ({args.surrogate_model}) on ({t.__name__}) is {final_fooling_rate}\n')

    except KeyboardInterrupt:
        print("\n[INFO] KeyboardInterrupt detected. Saving current UAP and exiting...")
        if uap is not None and filename is not None:
            np.save(filename + "_INTERRUPTED.npy", uap.cpu().detach().numpy())
            print(f"[INFO] UAP saved to {filename + '_INTERRUPTED.npy'}")
        else:
            print("[WARNING] No UAP was generated to save.")
        return

    print('finish')

if __name__ == '__main__':
    main()