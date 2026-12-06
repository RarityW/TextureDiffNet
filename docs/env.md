# Experimental Environment

Tested and verified hardware/software configuration used for all training, ablation, robustness, and latency benchmarks.

## 1. Hardware

| Component | Specification |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090 D (24,564 MiB / ~24 GB VRAM) |
| GPU Driver | 580.76.05 |
| Platform | Cloud Linux GPU Container |

## 2. Software

| Component | Version |
| --- | --- |
| OS | Linux (64-bit) |
| Python | 3.10.8 |
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.2+cu132 |
| CUDA Runtime | 13.0 (`torch.cuda.is_available() == True`) |
| NumPy | 2.2.6 |
| pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| matplotlib | 3.10.9 |
| Additional | torchinfo, pillow, tqdm |

## 3. Reproducibility Notes

- Global random seed is fixed to `42` across data splitting, weight initialization, and `DataLoader` sampling.
- Check `nvidia-smi` before launching full runs (`batch_size=32` uses ~6–8 GB VRAM with FP16 AMP enabled).
- Full environment verification command:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
nvidia-smi
```
