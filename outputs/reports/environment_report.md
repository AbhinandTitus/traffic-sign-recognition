# Environment Report

Generated: 2026-03-20

## System
- OS: Pop!_OS Linux
- Python: 3.10.12
- Shell: zsh

## GPU
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU
- VRAM: 5.7 GB (usable ~5.3 GB after system overhead)
- Driver: 580.119.02
- CUDA Version: 13.0 (driver), using CUDA 12.1 toolkit

## Python Environment
- Virtual Environment: /home/fortwolf/projects/img_proj/.venv
- PyTorch: 2.5.1+cu121
- torchvision: 0.20.1+cu121
- CUDA Available: True

## Key Library Versions
| Library | Version |
|---------|---------|
| torch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| timm | 1.0.25 |
| ultralytics | 8.4.24 |
| opencv-python | 4.13.0 |
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| scikit-learn | (latest) |
| albumentations | (latest) |
| streamlit | (latest) |

## Training Configuration
- Default device: cuda
- Mixed precision: enabled (torch.cuda.amp)
- Batch sizes: 64 for classifiers, 16-32 for detectors
- Pin memory: enabled for DataLoaders
- CuDNN benchmark: enabled

## Notes
- RTX 3060 Laptop has 6GB total VRAM (5.7 GB reported)
- Using mixed precision to maximize batch sizes
- Gradient accumulation used if memory tight
