# WaveMux

Video denoising with adaptive wavelet routing. Each five-frame RGB window produces one restored center frame.

## Setup

Use Python 3.12 and run from the project root. For CPU, replace `cu130` with `cpu` and use `--device cpu`.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

## Data

Set `paths.data_root` in [configs/wavemux.yaml](configs/wavemux.yaml). Relative paths start at the config directory. Place consecutive clean RGB frames in separate scene folders.

| Split | Example |
| --- | --- |
| Training | `data/uhd/train/scene_01/000000.png` |
| Validation | `data/uhd/val/scene_02/000000.png` |

Use distinct scenes, at least five frames per scene and a constant resolution within each scene. The default batch needs at least two training windows. Training frames must be at least 384 × 384. Noise is added automatically.

## Train

```bash
python train.py --device cuda
```

Resume with `python train.py --resume runs/wavemux/last.pth`. Training saves the best validation EMA in `runs/wavemux/best.pth`.

## Denoise

```bash
python denoise.py --ckpt runs/wavemux/best.pth --input input.mp4 --out restored
```

Use a video or a frame directory as input and an empty output folder. PNGs use the original zero-based frame indices. Add `--edges replicate` to include boundary frames. Use `--lam` to override the saved routing price.

## Train a baseline

```bash
python -m pip install torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-baselines.txt
python train_baseline.py --model fastdvdnet --download --device cuda


```
Baseline repositories
We acknowledge the authors of the following upstream implementations. The baseline adapters in this repository support retraining on the shared UHD data and degradation pipeline.
Method	Model argument	Upstream repository	Pinned revision
FastDVDnet	`fastdvdnet`	m-tassano/fastdvdnet	`c8fdf61`
BSVD-32 / BSVD-64	`bsvd32` / `bsvd64`	ChenyangQiQi/BSVD	`29a6f05`
Shift-Net-s / Shift-Net+	`shift_s` / `shift_plus`	dasongli1/Shift-Net	`450a4f2`
ASwin	`aswin`	LLindn/ASwin-Video-Denoising	`cb57e1a`
RVRT	`rvrt`	JingyunLiang/RVRT	`a5d406c`
RViDeformer-L	`rvideformer_l`	cao-cong/RViDeformer	`4b3f274`
The `--download` option retrieves only the required upstream files at the revisions recorded in `baselines/sources.lock.json` and verifies their SHA-256 digests. Baseline-specific compatibility adapters are located in `baselines/adapters/`. Upstream code remains subject to its respective copyright and license terms. Please refer to the original repositories and cite the corresponding papers when using these methods.


Choose `fastdvdnet`, `bsvd32`, `bsvd64`, `shift_s`, `shift_plus`, `aswin`, `rvrt` or `rvideformer_l`. The first run fetches and verifies the selected [upstream files](baselines/sources.lock.json) under `third_party/`. Reuse the same data and configuration. Add `--resume` to continue from `runs/baselines/<model>/train/last.pth`.
