# HPSR-UAP · NeurIPS 2026

**Learning Data-Free Universal Adversarial Perturbation with Hybrid Priors and Gradient-Guided Sharpness Regularization**

Zhi Tan, Jiazheng Cui, Wenwen Zhang, Yiran Liu, Guodong Liu, Chris Ding, and Di Ming

[Conference page](https://nips.cc/virtual/2026/loc/sydney/poster/155385) · [Repository](https://github.com/AdvML-Group/HPSR-UAP) · [Citation](#citation)

HPSR-UAP learns a single, image-agnostic adversarial perturbation by combining **adaptive hybrid-prior reweighting** with **gradient-guided sharpness regularization**. Gaussian, Jigsaw, and Perlin priors provide complementary synthetic inputs, while neighborhood-aware optimization encourages flatter solutions and improves transferability across models.

This repository contains the **HPSR-UAP (w/PSP)** implementation, PSP-UAP single-prior training, and ImageNet CNN evaluation. The paper also studies integrations with GD-UAP and TRM-UAP, additional datasets, vision-language transfer, and spatial regularity.

## Method

![Overview of HPSR-UAP, showing hybrid-prior generation, gradient-guided neighborhood sampling, adaptive weighting, and the optimization objective.](assets/hpsr_overview.png)

*Framework overview from Figure 2 of the paper.*

1. **Generate hybrid priors.** Sample Gaussian, Jigsaw, and Perlin inputs using curriculum schedules.
2. **Adapt the prior weights.** Measure prediction discrepancies between clean and perturbed prior groups and dynamically balance their contributions.
3. **Explore a gradient-guided neighborhood.** Construct a neighboring perturbation using the previous update direction.
4. **Regularize local sharpness.** Combine the weighted activation objective with a penalty on the current-to-neighbor loss discrepancy.
5. **Project the perturbation.** Enforce the prescribed $\ell_\infty$ bound after each optimization step.

The paper uses a single-neighbor approximation in its main experiments. It also introduces multi-granularity block-wise similarity analysis to study the relationship between spatial repetition and attack performance.

## Installation

The paper reports experiments in PyTorch on a single NVIDIA RTX 4090. Dependency versions are pinned in `requirements.txt`.

```bash
git clone https://github.com/AdvML-Group/HPSR-UAP.git
cd HPSR-UAP

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install a CUDA-enabled PyTorch and TorchVision pair matched to your driver using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the remaining dependencies from `requirements.txt`. The examples in this README use Bash.

```bash
python -m pip install -r requirements.txt

python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
python main_HPSR.py --help
```

> **Note:** `requirements.txt` pins `torch==1.11.0` / `torchvision==0.12.0`, which ship with CUDA 11.3/11.5 wheels and may not run on newer GPUs (e.g. RTX 4090 / Ada). On such GPUs, install a newer torch (2.x) and matching torchvision from the selector above instead of the pinned versions.

Pretrained ImageNet models are loaded through TorchVision. Missing weights are downloaded into the directory selected by `--torch_hub_dir`, which defaults to `./TorchHub`.

## Data preparation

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

**Data-free optimization uses synthetic priors for gradient updates.** The current training entrypoint also reads real validation images to monitor fooling rate and determine stopping. Its loader creates two 1,000-image subsets and uses the first for monitoring, so the supplied folder must contain at least 2,000 images when crafting a UAP. Final evaluation runs over the entire supplied folder.

Fooling rate measures the fraction of images whose predicted class changes after adding the perturbation. Evaluation clips the perturbed image to `[0, 1]` and applies ImageNet normalization.

$$
\mathrm{FR}(\delta) = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\!\left[f\!\left(\mathrm{clip}(x_i + \delta, 0, 1)\right) \ne f(x_i)\right].
$$

Here, $f$ includes ImageNet normalization and the model prediction.

## Craft a UAP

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
  --sharpness 4 \
  --neighbor_step 0.01 \
  --alpha 0.5 \
  --seed 126 \
  --device cuda:0 \
  --torch_hub_dir ./TorchHub \
  --uap_save_dir "$RUN_DIR/final" \
  --output_dir "$RUN_DIR"
```

Without `--uap_path`, the entrypoint crafts a perturbation, saves a NumPy array, and evaluates it on the default five-model target set. The default perturbation budget is `10/255`, and the default UAP learning rate is `0.1`. Each training branch allows up to 10,000 iterations, with stopping controlled by fooling-rate monitoring and `--patience_interval`.

### HPSR parameters from the paper

The paper and CLI use different parameter names. In Appendix C.2, the prior-weighting exponent $\alpha$ maps to `--sharpness`, the neighborhood step $\gamma$ maps to `--neighbor_step`, and the regularization weight $\lambda$ maps to `--alpha`.

| Surrogate | `--sharpness` | `--neighbor_step` | `--alpha` |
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

### Batch experiments

Edit the path variables at the top of `HPSR_ALL.sh` for your machine, including the dataset, Torch Hub cache, output directories, device, and the `DIFF_METRIC`/`MODE` switches. Then run the script from the repository root.

```bash
bash HPSR_ALL.sh
```

The active configuration runs **AlexNet, VGG16, VGG19, ResNet152, and GoogleNet with seed 126**. Update `MODELS`, `SEEDS`, and the corresponding parameter arrays to change the sweep.

**The included ResNet152 batch configuration differs from Appendix C.2.** The script currently uses `--sharpness 4 --alpha 1`. The paper specifies `--sharpness 0.5 --alpha 2`, with `--neighbor_step 0.005` in both configurations. For paper-aligned experiments, update the ResNet152 entries in the `SHARPNESS` and `ALPHA` arrays.

Use a separate output directory for each model, seed, and configuration. Several intermediate filenames omit the seed, and the final filename omits settings such as `--epsilon` and `--neighbor_step`.

### Single-prior experiments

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

## Evaluate a saved UAP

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

## Arguments

| Argument | Default | Purpose |
| --- | --- | --- |
| `--surrogate_model` | `googlenet` | Backbone used to craft the perturbation. |
| `--prior` | `gauss` | Select `hybrid` for HPSR, or `gauss`, `jigsaw`, `perlin`, or the literal `None`. |
| `--epsilon` | `10/255` | Maximum absolute perturbation in `[0, 1]` pixel units. |
| `--uap_lr` | `0.1` | Adam learning rate for the perturbation. |
| `--sharpness` | `1` | Exponent controlling adaptive prior-group weights. |
| `--neighbor_step` | `0.1` | Step size for the gradient-guided neighboring perturbation. |
| `--alpha` | `1` | Weight of the neighborhood-loss regularizer. |
| `--p_active` | disabled | Enable the positive-activation objective. |
| `--p_rate` | `0.65` | Fraction of convolutional layers included when `--p_active` is enabled. |
| `--re_weight` | disabled | Enable PSP sample reweighting. |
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

## Models and preprocessing

Accepted surrogate names are `alexnet`, `vgg16`, `vgg19`, `resnet50`, `resnet152`, `densenet121`, `mobilenet_v3_large`, `inception_v3`, `googlenet`, `convnext_large`, `efficientnet_b0`, `efficientnet_b2`, and `regnet_y_8gf`.

Model preparation sets the perturbation size automatically to **299 × 299** for Inception-v3, **260 × 260** for EfficientNet-B2, and **224 × 224** for the other models. This initialization also sets the effective value of `--delta_size`.

## Repository structure

```text
HPSR-UAP/
├── README.md                 Project documentation
├── main_HPSR.py              CLI, model loading, generation, and evaluation
├── HPSR_UAP.py               Hybrid-prior and single-prior optimization
├── loss.py                  Activation losses, prior generation, and fooling rate
├── functions.py             Data loading, model preparation, and preprocessing
├── semantic_aug.py          Cropping, rotation, scaling, and block shuffling
├── strategy.py              Hybrid-prior curriculum schedules
├── HPSR_ALL.sh              Multi-model experiment launcher
├── HPSR_README.md           Historical experiment commands
└── assets/
    └── hpsr_overview.png    Framework figure from the paper
```

`HPSR_README.md` includes historical commands for a broader collection of experiments. The commands in this README use the entrypoint available in this checkout.

## Saved outputs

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

## Reproducibility notes

- **Validation protocol.** Periodic monitoring uses a 1,000-image subset, and final evaluation uses the full supplied folder. Record the folder contents and protocol when comparing results.
- **Random state.** The data loader resets Python, NumPy, and Torch RNGs using its default seed of 126. cuDNN deterministic mode is enabled and benchmarking is disabled. Account for this behavior when designing multi-seed experiments.
- **Input transformations.** The hybrid branch currently applies transformations inside `_build_semantic_samples`. The `--input_transform` switch controls transformations in the single-prior branch. A hybrid transformation ablation requires changing that function.
- **Training length.** `max_iter = 10000` is defined in both optimization functions in `HPSR_UAP.py`. Adjust those definitions to change the iteration limit.
- **Memory use.** `--batch_size` controls validation memory. Synthetic training memory also depends on `--num_copies`, `--prior_batch`, model size, and curriculum growth. Record any changes to these settings with your results.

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

## Acknowledgments and contact

We acknowledge the data-free UAP research and implementations of GD-UAP, TRM-UAP, and PSP-UAP that underpin the comparisons and integrations in this work.

For questions about the paper or implementation, contact Zhi Tan at `tanzhi0815@stu.cqut.edu.cn` or Di Ming at `diming@cqut.edu.cn`.
