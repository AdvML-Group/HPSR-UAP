# HPSR-UAP

[[Paper](https://nips.cc/virtual/2026/loc/sydney/poster/155385)] [[Supp](https://nips.cc/virtual/2026/loc/sydney/poster/155385)] [[Poster](https://nips.cc/virtual/2026/loc/sydney/poster/155385)] [[Video](https://nips.cc/virtual/2026/loc/sydney/poster/155385)]

The official implementation of [**\[NeurIPS 2026\] "Learning Data-Free Universal Adversarial Perturbation with Hybrid Priors and Gradient-Guided Sharpness Regularization", Zhi Tan, Jiazheng Cui, Wenwen Zhang, Yiran Liu, Guodong Liu, Chris Ding, and Di Ming.**](https://nips.cc/virtual/2026/loc/sydney/poster/155385)

## Introduction

HPSR-UAP learns a single, image-agnostic adversarial perturbation by combining **adaptive hybrid-prior reweighting** with **gradient-guided sharpness regularization**. Priors such as Gaussian, Jigsaw, and Perlin provide complementary synthetic inputs, while neighborhood-aware optimization encourages flatter solutions and improves transferability across models.

This repository contains the **HPSR-UAP (w/PSP)** implementation, PSP-UAP single-prior training, and ImageNet CNN evaluation. The paper also studies integrations with GD-UAP and TRM-UAP, additional datasets, vision-language transfer, and spatial regularity.

![Overview of HPSR-UAP, showing hybrid-prior generation, gradient-guided neighborhood sampling, adaptive weighting, and the optimization objective.](assets/hpsr_overview.png)

*Framework overview from Figure 2 of the paper.*

## Key Features

- **Generate hybrid priors**
  Sample inputs from priors such as Gaussian, Jigsaw, and Perlin using curriculum schedules.

- **Adapt the prior weights**
  Measure prediction discrepancies between clean and perturbed prior groups and dynamically balance their contributions.

- **Explore a gradient-guided neighborhood**
  Construct a neighboring perturbation using the previous update direction.

- **Regularize local sharpness**
  Combine the weighted activation objective with a penalty on the current-to-neighbor loss discrepancy.

- **Project the perturbation**
  Enforce the prescribed $\ell_\infty$ bound after each optimization step.

# Getting Start

## Dependencies
- PyTorch 1.11.0 (repository pin)
- TorchVision 0.12.0 (repository pin)
- See `requirements.txt` for the complete dependency list.

## Usage Instructions

- Install the dependencies

  The paper reports experiments in PyTorch on a single NVIDIA RTX 4090. Dependency versions are pinned in `requirements.txt`.

  ```bash
  git clone https://github.com/AdvML-Group/HPSR-UAP.git
  cd HPSR-UAP

  conda create -n hpsr-uap python=3.9 pip -y
  conda activate hpsr-uap
  ```

  Install a CUDA-enabled PyTorch and TorchVision pair matched to your driver using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the remaining dependencies from `requirements.txt`. The examples in this README use Bash.

  ```bash
  python -m pip install -r requirements.txt

  python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
  python main_HPSR.py --help
  ```

  > **Note:** `requirements.txt` pins `torch==1.11.0` / `torchvision==0.12.0`, which ship with CUDA 11.3/11.5 wheels and may not run on newer GPUs (e.g. RTX 4090 / Ada). On such GPUs, install a newer torch (2.x) and matching torchvision from the selector above instead of the pinned versions.

  Pretrained ImageNet models are loaded through TorchVision. Missing weights are downloaded into the directory selected by `--torch_hub_dir`, which defaults to `./TorchHub`.

- Prepare models and data

  Accepted surrogate names are `alexnet`, `vgg16`, `vgg19`, `resnet50`, `resnet152`, `densenet121`, `mobilenet_v3_large`, `inception_v3`, `googlenet`, `convnext_large`, `efficientnet_b0`, `efficientnet_b2`, and `regnet_y_8gf`.

  Model preparation sets the perturbation size automatically to **299 × 299** for Inception-v3, **260 × 260** for EfficientNet-B2, and **224 × 224** for the other models. This initialization also sets the effective value of `--delta_size`.

  Prepare the ImageNet validation images in the class-folder structure required by `torchvision.datasets.ImageFolder`. Set `--data_path` to the directory containing those class folders.

  ```text
  imagenet/
  └── val/
      ├── n01440764/
      │   ├── ILSVRC2012_val_00000293.JPEG
      │   └── ...
      ├── n01443537/
      │   └── ...
      └── ...
  ```

- Craft a UAP

  This example uses VGG16 with the HPSR parameters reported in Appendix C.2. Set `DATA_PATH` to your ImageNet validation folder.

  ```bash
  DATA_PATH=/path/to/imagenet/val
  RUN_DIR=./results/vgg16_seed126

  python main_HPSR.py \
    --surrogate_model vgg16 \
    --data_path "$DATA_PATH" \
    --prior hybrid \
    --p_active --p_rate 1.0 \
    --re_weight --temper 5 \
    --input_transform \
    --alpha 4 \
    --gamma 0.01 \
    --lam 0.5 \
    --seed 126 \
    --device cuda:0 \
    --torch_hub_dir ./TorchHub \
    --uap_save_dir "$RUN_DIR/final" \
    --output_dir "$RUN_DIR"
  ```

  Without `--uap_path`, the entrypoint crafts a perturbation, saves a NumPy array, and evaluates it on the default five-model target set. The default perturbation budget is `10/255`, and the default UAP learning rate is `0.1`. Each training branch allows up to 10,000 iterations, with stopping controlled by fooling-rate monitoring and `--patience_interval`.

  **HPSR parameters from the paper**

  The paper and CLI use different parameter names. In Appendix C.2, the prior-weighting exponent $\alpha$ maps to `--alpha`, the neighborhood step $\gamma$ maps to `--gamma`, and the regularization weight $\lambda$ maps to `--lam`.

  | Surrogate | `--alpha` | `--gamma` | `--lam` |
  | --- | ---: | ---: | ---: |
  | `alexnet` | 0.5 | 0.01 | 1.0 |
  | `vgg16` | 4.0 | 0.01 | 0.5 |
  | `vgg19` | 4.0 | 0.01 | 1.0 |
  | `resnet152` | 0.5 | 0.005 | 2.0 |
  | `googlenet` | 0.5 | 0.01 | 0.5 |
  | `resnet50` | 0.5 | 0.01 | 0.5 |
  | `densenet121` | 1.0 | 0.01 | 1.0 |
  | `mobilenet_v3_large` | 3.0 | 0.01 | 1.0 |
  | `inception_v3` | 0.5 | 0.01 | 1.0 |
  | `efficientnet_b2` | 0.1 | 0.01 | 1.0 |
  | `regnet_y_8gf` | 0.5 | 0.01 | 1.0 |

  These values configure HPSR on top of PSP-UAP. PSP-specific controls such as `--p_rate` and `--temper` should also be set for the selected backbone. The included batch script supplies the following PSP controls.

  | Surrogate | `--p_rate` | `--temper` |
  | --- | ---: | ---: |
  | `alexnet` | 1.0 | 1 |
  | `vgg16` | 1.0 | 5 |
  | `vgg19` | 0.9 | 5 |
  | `resnet152` | 0.65 | 3 |
  | `googlenet` | 0.55 | 5 |

  **Batch experiments**

  Edit the path variables at the top of `run_all.sh` for your machine, including the dataset, Torch Hub cache, output directories, device, and the `DIFF_METRIC`/`MODE` switches. Then run the script from the repository root.

  ```bash
  bash run_all.sh
  ```

  The active configuration runs **AlexNet, VGG16, VGG19, ResNet152, and GoogleNet with seed 126**. Update `MODELS`, `SEEDS`, and the corresponding parameter arrays to change the sweep.

  **The included ResNet152 batch configuration differs from Appendix C.2.** The script currently uses `--alpha 4 --lam 1`. The paper specifies `--alpha 0.5 --lam 2`, with `--gamma 0.005` in both configurations. For paper-aligned experiments, update the ResNet152 entries in the `ALPHA` and `LAM` arrays.

  `run_all.sh` writes each model-seed run into its own `<model>_seed<seed>` subdirectory under the configured output directories, so runs do not overwrite each other. When invoking `main_HPSR.py` directly, use a separate output directory per model, seed, and configuration — several intermediate filenames omit the seed, and the final filename omits settings such as `--epsilon` and `--gamma`.

  **Single-prior experiments**

  Select `gauss`, `jigsaw`, or `perlin` to use the PSP-UAP single-prior branch. For example, run a Gaussian-prior VGG16 experiment with the following command.

  ```bash
  python main_HPSR.py \
    --surrogate_model vgg16 \
    --data_path /path/to/imagenet/val \
    --prior gauss \
    --p_active --p_rate 1.0 \
    --re_weight --temper 5 \
    --input_transform \
    --seed 126 \
    --device cuda:0 \
    --uap_save_dir ./results/vgg16_gauss_seed126/final \
    --output_dir ./results/vgg16_gauss_seed126
  ```

  Hybrid-prior weighting and neighborhood regularization are implemented in the `hybrid` branch.

- Evaluate on CNN models

  Supply `--uap_path` to load a saved perturbation and run evaluation. Set `--surrogate_model` to the backbone used to craft that perturbation.

  ```bash
  python main_HPSR.py \
    --surrogate_model vgg16 \
    --data_path /path/to/imagenet/val \
    --uap_path /path/to/perturbation.npy \
    --batch_size 128 \
    --device cuda:0 \
    --torch_hub_dir ./TorchHub
  ```

  The default targets are **AlexNet, VGG16, VGG19, ResNet152, and GoogleNet**. Add `--additional_cnn` to evaluate the alternative target set of **ResNet50, DenseNet121, MobileNetV3-Large, Inception-v3, EfficientNet-B2, and RegNetY-8GF**. Run both configurations to cover both sets.

  The evaluator adjusts the UAP spatial size for the selected target model and appends fooling rates to a `.txt` file alongside the loaded `.npy`. For perturbations crafted with a different budget, pass the corresponding `--epsilon` during evaluation.

- Saved outputs

  With the default output settings, generated artifacts are organized as follows.

  ```text
  results/
  ├── final/
  │   ├── <run-name>.npy
  │   └── <run-name>.txt
  ├── midstate/
  │   └── <model>_<prior>_checkpoint_delta_iter_<iteration>.npy
  └── diverse_deltas/
      └── <model>_uap_<iteration>.png
  ```

  - Final perturbations have shape `(1, 3, H, W)` and are saved as NumPy arrays.
  - Periodic perturbation snapshots are saved every 400 iterations. `--uap_path` loads these arrays for evaluation.
  - Hybrid training records UAP visualizations via `save_diverse_deltas`.
  - Console fooling rates are formatted as percentages. Evaluation log files store rates on the `[0, 1]` scale.
  - `--uap_save_dir` and `--output_dir` independently control the final arrays and intermediate artifacts.

- Command-line arguments

  | Argument | Default | Purpose |
  | --- | --- | --- |
  | `--surrogate_model` | `googlenet` | Backbone used to craft the perturbation. |
  | `--prior` | `gauss` | Select `hybrid` for HPSR, or `gauss`, `jigsaw`, `perlin`, or the literal `None`. |
  | `--epsilon` | `10/255` | Maximum absolute perturbation in `[0, 1]` pixel units. |
  | `--uap_lr` | `0.1` | Adam learning rate for the perturbation. |
  | `--alpha` | `1` | Prior-weighting exponent (paper alpha). |
  | `--gamma` | `0.1` | Gradient-guided neighborhood step (paper gamma). |
  | `--lam` | `1` | Regularization weight (paper lambda). |
  | `--p_active` | enabled | Enable the positive-activation objective. |
  | `--p_rate` | `0.65` | Fraction of convolutional layers included when `--p_active` is enabled. |
  | `--re_weight` | enabled | Enable PSP sample reweighting. |
  | `--temper` | `0.7` | Temperature used by the discrepancy calculation. |
  | `--diff_metric` | `kl` | Activation-discrepancy metric: `kl` or `cosine`. |
  | `--mode` | `parallel` | Build priors all at once (`parallel`) or one at a time to lower memory (`serial`). |
  | `--num_copies` | `10` | Number of pseudo-semantic copies per prior sample. |
  | `--prior_batch` | `1` | Initial synthetic-prior batch size, updated by curriculum schedules. |
  | `--batch_size` | `128` | Real-image monitoring and evaluation batch size. |
  | `--patience_interval` | `5` | Stopping threshold for accumulated monitoring checks without improvement. |
  | `--seed` | `126` | Seed supplied to the entrypoint. |
  | `--device` | `cuda:0` | Requested compute device. |
  | `--uap_path` | unset | Load a perturbation for evaluation. |

  Run `python main_HPSR.py --help` for the complete CLI. The HPSR training example explicitly overrides several defaults to match the selected backbone.

- Reproducibility notes

  - **Random state.** The data loader resets Python, NumPy, and Torch RNGs using its default seed of 126. cuDNN deterministic mode is enabled and benchmarking is disabled. Account for this behavior when designing multi-seed experiments.
  - **Input transformations.** The hybrid branch currently applies transformations inside `_build_semantic_samples`. The `--input_transform` switch controls transformations in the single-prior branch. A hybrid transformation ablation requires changing that function.
  - **Training length.** `max_iter = 10000` is defined in both optimization functions in `HPSR_UAP.py`. Adjust those definitions to change the iteration limit.
  - **Memory use.** `--batch_size` controls validation memory. Synthetic training memory also depends on `--num_copies`, `--prior_batch`, model size, and curriculum growth. Record any changes to these settings with your results.

- Repository structure

  ```text
  HPSR-UAP/
  ├── README.md                 Project documentation
  ├── main_HPSR.py              CLI, model loading, generation, and evaluation
  ├── HPSR_UAP.py               Hybrid-prior and single-prior optimization
  ├── loss.py                  Activation losses, prior generation, and fooling rate
  ├── functions.py             Data loading, model preparation, and preprocessing
  ├── semantic_aug.py          Cropping, rotation, scaling, and block shuffling
  ├── strategy.py              Hybrid-prior curriculum schedules
  ├── run_all.sh               Multi-model experiment launcher
  └── assets/
      └── hpsr_overview.png    Framework figure from the paper
  ```

  The commands in this README use the entrypoint available in this checkout.

## Acknowledgments

We acknowledge the data-free UAP research and implementations of [GD-UAP](https://github.com/val-iisc/GD-UAP), [TRM-UAP](https://github.com/RandolphCarter0/TRMUAP), and [PSP-UAP](https://github.com/ChanhuiLee1111/PSP-UAP) that underpin the comparisons and integrations in this work.

## Citation

If this work contributes to your research, please cite the paper.

```bibtex
@inproceedings{tan2026hpsruap,
  title     = {Learning Data-Free Universal Adversarial Perturbation with Hybrid Priors and Gradient-Guided Sharpness Regularization},
  author    = {Tan, Zhi and Cui, Jiazheng and Zhang, Wenwen and Liu, Yiran and Liu, Guodong and Ding, Chris and Ming, Di},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://nips.cc/virtual/2026/loc/sydney/poster/155385}
}
```

## Contact

Zhi Tan: [tanzhi0815@stu.cqut.edu.cn](mailto:tanzhi0815@stu.cqut.edu.cn)

Di Ming: [diming@cqut.edu.cn](mailto:diming@cqut.edu.cn)
