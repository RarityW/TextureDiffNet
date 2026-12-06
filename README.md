# TextureDiffNet: Texture-Difference-Aware CNN for AI-Generated Image Detection

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **TextureDiffNet**, a lightweight dual-branch convolutional neural network that detects AI-generated images by contrasting high-pass noise residuals between **rich-texture** and **poor-texture** regions.

<p align="center">
  <img src="assets/architecture.png" width="95%" alt="TextureDiffNet Architecture"/>
</p>

---

## Highlights & Key Findings

- **Semantic-Decoupled Texture Contrast**: Splits each $256\times256$ image into $64$ patches ($32\times32$), scores local texture complexity via four-direction first-order pixel differences, and reconstructs Top-16 **rich-texture** and Bottom-16 **poor-texture** maps ($128\times128$) to erase macroscopic object semantics.
- **Frozen SRM High-Pass Residuals + Shared Backbone**: Extracts subtle high-frequency artifacts using 3 non-trainable SRM high-pass kernels (`register_buffer`), encoded via a weight-shared lightweight ResNet-18 (`width=32`, **2.99 M** trainable params — $3.7\times$ smaller than standard ResNet-18).
- **Strong In-Domain Accuracy & Honest OOD Diagnostics**:
  - Achieves **98.67% Accuracy** and **0.9993 ROC-AUC** on GenImage (Stable Diffusion v1.4, 12,000 images), outperforming `ResNet18Baseline` (+9.56%) and single-branch ablations (+2.17% / +1.34%).
  - **Candid Limitation & Recovery**: Unaugmented high-pass residual detectors suffer severe degradation under JPEG recompression (`QF=50`: 58.89% Acc) and cross-family transfer (`BigGAN`: 50.01% Acc). Introducing 50% random in-memory JPEG augmentation (`QF∈[50,95]`) recovers `QF=50` accuracy to **88.06%** (+29.17%) with only a 0.89% clean-set trade-off.

---

## Quantitative Results

### 1. In-Domain Benchmark & Ablation Study (GenImage SD v1.4, Test = 1,800)

| Model | Role | Params (M) | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BasicCNN` | Baseline 1 (4-layer CNN) | 1.21 | 0.9622 | 0.9706 | 0.9533 | 0.9619 | 0.9935 |
| `ResNet18Baseline` | Baseline 2 (Full-image ResNet-18) | 11.18 | 0.8911 | 0.9018 | 0.8778 | 0.8896 | 0.9552 |
| `OnlyRichNet` | Ablation 1 (Rich-texture branch only) | 2.86 | 0.9650 | 0.9686 | 0.9611 | 0.9649 | 0.9948 |
| `OnlyPoorNet` | Ablation 2 (Poor-texture branch only) | 2.86 | 0.9733 | 0.9702 | 0.9767 | 0.9734 | 0.9970 |
| **`TextureDiffNet`** | **Full Dual-Branch Contrast Model** | **2.99** | **0.9867** | **0.9878** | **0.9856** | **0.9867** | **0.9993** |

### 2. Robustness Under Post-Processing & Cross-Generator Generalization

| Model | Clean | JPEG QF95 | JPEG QF70 | JPEG QF50 | Blur ($\sigma=1.0$) | SD v1.5 (Zero-Shot) | BigGAN (Zero-Shot) | Latency (ms, BS=1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BasicCNN` | 0.9622 | 0.9289 | 0.9044 | 0.8806 | 0.8261 | 0.9565 | 0.5521 | **0.53** |
| `ResNet18Baseline` | 0.8906 | 0.8872 | 0.8828 | 0.8767 | **0.8717** | 0.8891 | 0.5230 | 1.73 |
| `TextureDiffNet` | **0.9867** | 0.7889 | 0.6200 | 0.5889 | 0.7750 | **0.9861** | 0.5001 | 2.41 |
| **`TextureDiffNet + JPEG Aug`** | 0.9778 | **0.9633** | **0.9167** | **0.8806** | 0.7678 | — | — | 2.41 |

<p align="center">
  <img src="assets/texture_process_vis.png" width="90%" alt="Texture Reconstruction and High-Pass Residuals"/>
</p>
<p align="center">
  <img src="assets/robustness_curves.png" width="90%" alt="Robustness Curves Under Degradation"/>
</p>

---

## Quick Start

### 1. Installation

Tested on Linux with Python 3.10.8, PyTorch 2.14.1+cu130, and RTX 4090 D (24 GB). See [docs/env.md](docs/env.md) for full environment details.

```bash
git clone https://github.com/RarityW/TextureDiffNet.git
cd TextureDiffNet
pip install -r requirements.txt
pip install torchinfo
```

### 2. Data Preparation

Organize images under `data/raw/{real,fake}/` (supports recursive scan of `.jpg/.png/.webp/...`, corrupted or `<32px` images are filtered automatically).

**Option A — GenImage (Stable Diffusion v1.4 test split, 12,000 images):**
```bash
bash tools/dl_genimage_sd14.sh ./datasets/genimage_sd14_test
python tools/from_genimage_arrow.py \
    --arrow_dir ./datasets/genimage_sd14_test \
    --out data/raw \
    --per_class 6000
```

**Option B — Custom Real/Fake Folders:**
```bash
python tools/from_folders.py --src /path/to/your_data --out data/raw --per_class 8000 --size 256
```

Verify data integrity and 7 : 1.5 : 1.5 stratified split (`8399 / 1801 / 1800` for 12k samples):
```bash
python dataset.py --data_dir data/raw --batch_size 8
```

### 3. Smoke Test (Synthetic Data, ~30s)

```bash
python make_smoke_data.py --out data/demo --num 100
python train_and_eval.py --data_dir data/demo --fast_test
```

### 4. Training & Evaluation

Train all 5 models (20 epochs, `AdamW` + `CosineAnnealingLR` + FP16 AMP, seed=42) and generate 300-dpi figures:

```bash
nohup bash run_all.sh > outputs/logs/nohup_run_all.log 2>&1 &
```

Or run selected models directly:
```bash
python train_and_eval.py \
    --data_dir data/raw --epochs 20 --batch_size 32 --lr 1e-3 \
    --max_samples 20000 --num_workers 8 --seed 42 \
    --models TextureDiffNet,ResNet18Baseline
```

Re-render visualization figures from saved predictions/history:
```bash
python visualize.py --output_dir outputs
```

### 5. Robustness, Anti-Compression Training & Cross-Generator Evaluation

```bash
# JPEG compression (QF 95/90/70/50), Gaussian blur (sigma=1.0), and latency benchmark
python tools/robustness_eval.py --data_dir data/raw --output_dir outputs

# Retrain TextureDiffNet with 50% random in-memory JPEG recompression (QF in [50, 95])
python tools/finetune_jpeg_aug.py --data_dir data/raw --output_dir outputs

# Zero-shot evaluation on another generator (e.g., SD v1.5 or BigGAN)
python tools/cross_generator_eval.py --data_dir ./datasets/gen_sd15 --output_dir outputs
```

---

## Project Structure

```text
TextureDiffNet/
├── assets/                   # Showcase figures for README
├── docs/
│   └── env.md                # Tested hardware/software environment
├── outputs/
│   ├── metrics_summary.csv   # Main benchmark & ablation metrics
│   ├── robustness.csv        # JPEG & Gaussian blur evaluation
│   ├── robustness_aug.csv    # JPEG-augmented TextureDiffNet results
│   ├── cross_generator_with_drop.csv
│   ├── latency.csv           # Single-image inference latency & FPS
│   ├── model_summary.txt     # Layer-by-layer torchinfo breakdown
│   └── RESULTS.md            # Detailed benchmark notes
├── tools/
│   ├── dl_genimage_sd14.sh   # Parallel downloader for GenImage SD v1.4
│   ├── dl_genimage_split.sh  # Parallel downloader for other GenImage splits
│   ├── from_genimage_arrow.py
│   ├── from_folders.py
│   ├── make_dataset_stats_fig.py
│   ├── make_figures_extra.py
│   ├── robustness_eval.py
│   ├── finetune_jpeg_aug.py
│   └── cross_generator_eval.py
├── dataset.py                # Scanning, integrity check, 7:1.5:1.5 split, transforms
├── models.py                 # BasicCNN, ResNet18Baseline, TextureDiffNet, ablations
├── train_and_eval.py         # Training loop, AMP, checkpointing, metric export
├── visualize.py              # 300-dpi plots (curves, ROC, confusion matrix, error cases)
├── make_smoke_data.py        # Synthetic smoke-test data generator
├── run_all.sh                # One-click full benchmark runner
└── requirements.txt
```

---

## Acknowledgements

This codebase builds upon insights and open benchmarks from:
- [GenImage](https://arxiv.org/abs/2306.08571) (NeurIPS 2023)
- [PatchCraft](https://arxiv.org/abs/2311.12397) (Rich and Poor Texture Contrast)
- [SRM](https://ieeexplore.ieee.org/document/6197267) (Rich Models for Steganalysis of Digital Images, IEEE TIFS 2012)

## Citation

If you find this repository helpful in your research, please consider citing:

```bibtex
@misc{texturediffnet2026,
  title  = {TextureDiffNet: Texture-Difference-Aware Convolutional Neural Network for AI-Generated Image Detection},
  year   = {2026},
  url    = {https://github.com/RarityW/TextureDiffNet}
}
```
