# WaveMux

Video denoising with adaptive wavelet routing. Each five-frame RGB window produces one restored center frame.

## Train a baseline

```bash
python -m pip install torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-baselines.txt
python train_baseline.py --model fastdvdnet --download --device cuda
```

Choose `fastdvdnet`, `bsvd32`, `bsvd64`, `shift_s`, `shift_plus`, `aswin`, `rvrt` or `rvideformer_l`. The first run fetches and verifies the selected [upstream files](baselines/sources.lock.json) under `third_party/`. Reuse the same data and configuration. Add `--resume` to continue from `runs/baselines/<model>/train/last.pth`.

## Setup

Use Python 3.12 and run from the project root. For CPU, replace `cu130` with `cpu` and use `--device cpu`.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

## Train

```bash
python train.py --device cuda
```

## Baseline
https://github.com/LLindn/ASwin-Video-Denoising; https://github.com/LLindn/ASwin-Video-Denoising; https://github.com/chenyangqiqi/bsvd; https://github.com/dasongli1/Shift-Net; 

## Data

Set `paths.data_root` in [configs/wavemux.yaml](configs/wavemux.yaml). Relative paths start at the config directory. Place consecutive clean RGB frames in separate scene folders.

| Split | Example |
| --- | --- |
| Training | `data/uhd/train/scene_01/000000.png` |
| Validation | `data/uhd/val/scene_02/000000.png` |

Use distinct scenes, at least five frames per scene and a constant resolution within each scene. The default batch needs at least two training windows. Training frames must be at least 384 × 384. Noise is added automatically.


