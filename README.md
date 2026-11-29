# Adapting BiSeNetV2 to adverse conditions (CO3133 Deep Learning, assignment 261)

This repository holds the code, configurations and evaluation protocol for a course project on **semantic
segmentation under adverse conditions**. A BiSeNetV2 model trained on Cityscapes (normal conditions) is evaluated on
the adverse-condition images of ACDC (fog, night, rain, snow). The backbone stays frozen and only a small set of
parameters or statistics is adapted.

Status of the work in this repository:

| Item | State |
|---|---|
| Data pipeline, splits, metrics, evaluation protocol | done |
| B0: original model, no adaptation | done (numbers below) |
| B1: AdaBN (re-estimate BatchNorm statistics on unlabeled adverse-condition images) | done, three variants (numbers below) |
| B2 (BN affine parameters), B3 (decoder only) | pending |
| Proposed method P, comparison, ablation, cost, final test run | pending |

Everything here was run on one Windows laptop (RTX 3050 Laptop GPU, 4 GiB). **Nothing has been run on Google Colab
yet**; the Colab recipe below is untested.

## 1. Repository layout

```
configs/      YAML for every run (base.yaml, eval_*.yaml, adapt_*.yaml, paths_*.yaml)
src/data/     ACDC and Cityscapes datasets, transforms, label mapping
src/models/   BiSeNetV2 (vendored from CoinCheung/BiSeNet, MIT) and the build/load helpers
src/engine/   metrics (confusion matrix, mIoU), prediction, AdaBN, runtime setup, logging, seeds
scripts/      command-line entry points (see sections 3, 5, 6 and 7)
splits/       file lists of the group's train / validation split of ACDC train (committed, treat as frozen)
data_lists/   file listings (names only) of the original archives, used to check structure without the data
tests/        pytest suite
docs/         protocol.md (preprocessing and evaluation rules), HANDOFF.md (internal notes, Vietnamese)
```

`runs/` (logs and metrics of each run), `pretrained/`, `data_sample/` and any dataset folder are created locally and
are git-ignored.

## 2. Installation

### Local

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\activate     Windows Git Bash: source .venv/Scripts/activate
# Install torch first (the code does not use torchvision), the CUDA build that matches your driver, following the
# official PyTorch installation instructions on pytorch.org (no index URL is given here on purpose).
pip install -r requirements.txt
```

Two files list the dependencies:

- `requirements.txt` is the **minimum**: lower bounds inferred from the APIs the code uses, no upper bounds, so that an
  existing torch/OpenCV (for example on Colab) can be kept. The lower bounds have **not** been tested below the
  versions in the lock file.
- `requirements-lock.txt` is the set that was **tested on one machine** (direct dependencies only). For torch it
  says `2.11.0`; the tested build is `2.11.0+cu130` from the PyTorch index, which cannot be installed from the default
  PyPI index, so install torch as described above first. `scripts/check_env.py` compares your environment with this file.

Install the CUDA build of torch **before** `pip install -r requirements.txt`, otherwise pip may install a CPU-only
build. A CUDA GPU is needed for the evaluation and adaptation scripts (`device: cuda` in their configs; they stop with a
message if CUDA is not usable); the unit tests run on CPU.

Tested with:

| Package | Version |
|---|---|
| Python | 3.13.0 |
| torch | 2.11.0+cu130 |
| torchvision | 0.26.0+cu130 (installed but not used by the code) |
| numpy | 2.1.3 |
| opencv-python(-headless) | 4.12.0 |
| Pillow | 11.0.0 (installed but not used by the code) |
| PyYAML | 6.0.2 |
| pytest | 9.0.2 |

It has **not** been tested with the Python/torch versions that Colab provides.

Run Python scripts with UTF-8 enabled (`python -X utf8 ...`); log messages contain non-ASCII text.

## 3. Data

Both datasets are non-commercial and must be obtained by you from the official Cityscapes and ACDC websites after
registering and accepting their licenses. This repository contains no download links and no credentials, and it must
never contain any. Data live **outside** the repository.

Archives used:

| Dataset | Archive | Used part |
|---|---|---|
| Cityscapes | `gtFine_trainvaltest.zip` | `gtFine/val` only |
| Cityscapes | `leftImg8bit_trainvaltest.zip` | `leftImg8bit/val` only |
| ACDC | `gt_trainval.zip` | semantic labels (`*_gt_labelTrainIds.png`) of `train` (and `val`, which is the test set) |
| ACDC | `rgb_anon_trainvaltest.zip` | adverse-condition images of `train` (and `val`); the `*_ref` images and the unlabeled test split are not used |

Roles: ACDC `train` (1,600 images) is split by recording into the group's train (1,198) and validation (402) lists in
`splits/`; all design and hyper-parameter decisions use validation only. ACDC `val` (406 images) is the **test set**
and is evaluated once at the very end; the dataset class refuses to read it unless `allow_test=True` is passed
explicitly. Only the unit tests of that guard pass it; no script or library code does. Cityscapes `val` (500 images) measures how much normal-condition
quality is kept; it is used for the B0 sanity check and the final evaluation, never to choose a configuration.

Set the paths:

```bash
cp configs/paths_local.example.yaml configs/paths_local.yaml   # then edit; the copy is git-ignored
```

Keys read by the scripts: `pretrained_ckpt`, `runs_dir`, `cityscapes_root` (folder containing `leftImg8bit/` and
`gtFine/`), `acdc_trainval_root` (folder containing `rgb_anon/` and `gt/` of ACDC train), `data_sample_dir`. The keys
`acdc_raw_dir`, `acdc_gt_zip`, `acdc_rgb_zip`, `pack_output_dir` are only used by `scripts/pack_subsets.py`.

Preparing `acdc_trainval_root` and `data_sample/` from the two original ACDC archives:

```bash
python -X utf8 scripts/pack_subsets.py --dataset acdc --dry-run   # only counts files
python -X utf8 scripts/pack_subsets.py --dataset acdc             # writes three zips into pack_output_dir
```

Extract `acdc_trainval_dev.zip` into `acdc_trainval_root`, and `data_sample.zip` (3 train images per condition) into
`data_sample/`. **Leave `acdc_val_TEST.zip` zipped.** For Cityscapes extract the two archives so that
`<cityscapes_root>/leftImg8bit/val/...` and `<cityscapes_root>/gtFine/val/...` exist (other folders are ignored).

Making `cityscapes_val.zip` (the Cityscapes validation sub-archive used on Colab, section 10) from that extracted
`cityscapes_root`:

```bash
python -X utf8 scripts/pack_subsets.py --dataset cityscapes --dry-run   # only counts files and bytes
python -X utf8 scripts/pack_subsets.py --dataset cityscapes             # writes cityscapes_val.zip into pack_output_dir
python -X utf8 scripts/pack_subsets.py --dataset cityscapes --verify    # re-check an existing zip (does not rewrite it)
```

It reads `cityscapes_root` and `pack_output_dir` from `configs/paths_local.yaml` (not from the two original Cityscapes
zip files) and refuses to overwrite an existing `cityscapes_val.zip`. It keeps only `leftImg8bit/val/<city>/*_leftImg8bit.png`
and `gtFine/val/<city>/*_gtFine_labelIds.png` (other label files and `polygons.json` are skipped); entry names use `/`, so
unzipping into a folder gives `<folder>/leftImg8bit/val/...` and `<folder>/gtFine/val/...`. Entries are stored without
compression with a fixed date and permissions, in sorted order.

Result on the machine used for the measurements: 1,000 entries (500 images + 500 labels), 1,191,016,726 bytes (about 1.19 GB),
sha256 `f1bb82b0716110a6f200bff1d53630fef34fcc50ad219fe745ec62ec5a8832c7`. `--verify` found all 1,000 entries present with matching sha256 against the source files, no entry name containing a
backslash, and, after extracting to a temporary folder outside the repository, 500 image-label pairs readable by
`src/data/cityscapes_val.py` (three images were loaded). Packing twice (the second time into a different folder) gave the same sha256; other machines were not checked.

After copying the zip (for example from Drive), check it against that hash:

```bash
sha256sum cityscapes_val.zip                                   # Linux/macOS/Git Bash
```
```powershell
Get-FileHash cityscapes_val.zip -Algorithm SHA256              # Windows PowerShell
```
Unzipping on a real Colab session has **not** been checked.

## 4. Checkpoint

Pre-trained BiSeNetV2 weights (Cityscapes) come from the CoinCheung/BiSeNet **release 0.1.0**:

```
https://github.com/CoinCheung/BiSeNet/releases/download/0.1.0/model_final_v2_city.pth
```

Save it as `pretrained/model_final_v2_city.pth` and verify it:

```bash
sha256sum pretrained/model_final_v2_city.pth
# expected 8eb11fd679610d892ccbbd777c5e9338ce0aa9ece70f8f420532eb4cbe242b80
```

(On Windows PowerShell: `Get-FileHash pretrained/model_final_v2_city.pth -Algorithm SHA256`.)

Warning: an older checkpoint with a decoder head of width 1024 (found locally; its release tag was not recorded) does
**not** load with the current configs (`model.head_mid_chan: 256` in `configs/base.yaml`, matching the model code). The evaluation scripts print and
store the checkpoint hash in every `metrics.json`; compare it with the value above.

## 5. Quick checks

```bash
python -X utf8 -m pytest -q
```

Tests that need local data, the checkpoint, or git-ignored reference files skip themselves with a stated reason; on a
clean clone expect a few skips and no failures.

Four scripts take **no arguments** and run immediately (do not call them with `--help`). `check_checkpoint.py` and
`check_batch_invariance.py` write a log folder under `runs/`; `smoke_loader.py` and `check_env.py` only print to the screen.

| Script | What it does | Needs |
|---|---|---|
| `scripts/check_env.py` | prints Python/torch/numpy/OpenCV/PyYAML/psutil versions, CUDA status (`is_available` and `device_count`), GPU name and VRAM, and compares them with `requirements-lock.txt`; warns on mismatch or a missing package, never refuses to run | nothing (no data, no checkpoint, writes no files) |
| `scripts/check_checkpoint.py` | strict-loads the checkpoint (train-mode model: 383 keys) and non-strictly in eval mode, then predicts the 12 sample images and prints a sanity pixel accuracy | `configs/paths_local.yaml`, checkpoint in `pretrained/`, `data_sample/`; runs on CPU |
| `scripts/check_batch_invariance.py` | checks that predictions do not depend on batching (2 images at once vs. one by one) | `configs/paths_local.yaml`, checkpoint, `data_sample/`; runs on CPU |
| `scripts/smoke_loader.py` | loads `data_sample/` in eval and train mode, prints shapes, value ranges, label sets, read time, and checks seed reproducibility | `configs/paths_local.yaml`, `data_sample/` only, CPU |

`data_sample/` holds original ACDC train images (3 per condition, 12 in total); 3 of the 12 belong to
`splits/acdc_valid.txt`. It is used only for these sanity checks and never to choose a configuration.

Expected B0 numbers (section 6) are the quickest end-to-end check of data, checkpoint and metric code.

## 6. Reproducing B0 (original model)

Single-scale, no flip, batch 1, fp32 (TF32 off, `cudnn.benchmark=False`), native resolution rounded up to a multiple
of 32 (ACDC 1080x1920 is fed as 1088x1920; Cityscapes 1024x2048 unchanged), logits upsampled to the label size, argmax.
mIoU is the standard `TP/(TP+FP+FN)` accumulated over the whole split (not the "+1" variant of the original repository).

```bash
python -X utf8 scripts/eval_model.py --config configs/eval_b0_cityscapes.yaml --dataset cityscapes_val
python -X utf8 scripts/eval_model.py --config configs/eval_b0_acdc_valid.yaml --dataset acdc_valid
```

Each run creates `runs/<name>_<timestamp>/` with the config copy, `log.txt` and `metrics.json`.

| Run | mIoU (%) | pixel acc (%) | Notes |
|---|---|---|---|
| B0, Cityscapes val (500 images) | 74.60 | 95.67 | the "+1" variant used by the original repository gives 74.60 as well, against its published 74.52 |
| B0, ACDC validation (402 images) | 25.35 | 60.50 | per condition below |

ACDC validation, B0, mIoU (%): fog 25.42, night 11.18, rain 32.74, snow 25.08. Every mean covers 19 classes.
The numbers were measured on an RTX 3050 Laptop GPU; the last digits may differ on another GPU (not checked).

## 7. Reproducing B1 (AdaBN)

AdaBN re-estimates the BatchNorm running mean and variance on unlabeled adverse-condition images from ACDC train; no
parameter is trained. Only the 54 BatchNorm layers on the inference path change (the 8 BatchNorm layers of the
auxiliary training heads keep the checkpoint values). One set of statistics is shared by all four conditions.

Run the sensitivity variants (momentum, pooled1) **before** the main exact variant. The exact adaptation script
compares its statistics with the momentum and pooled1 statistics (a report-only check) if those files already exist,
and skips that comparison with a log message if they do not.

**Sensitivity variants (momentum, pooled1)** use all 1,198 train images in one pass (about 3.5 minutes) and are
produced together by one command:

```bash
python -X utf8 scripts/adapt_bn.py --config configs/adapt_bn.yaml --method momentum
python -X utf8 scripts/eval_model.py --config configs/eval_b1_adabn_acdc_valid.yaml --dataset acdc_valid     # momentum
python -X utf8 scripts/eval_model.py --config configs/eval_b1s_adabn_pooled1_acdc_valid.yaml --dataset acdc_valid  # pooled1
```

- *momentum*: BatchNorm in train mode with `momentum=None`, i.e. the average of per-batch statistics.
- *pooled1*: in the same single pass, the exact pooled mean/variance of every layer's input, but the layers are
  normalised with per-batch statistics while the pass runs (earlier layers do not yet use their final statistics),
  so it differs from the exact layer-wise method.

**B1 (main) = exact layer-wise AdaBN.** Layers are processed in execution order; for layer *k* all earlier layers use
their already-fixed statistics, and layer *k* collects the exact pooled mean and unbiased variance of its input over
every pixel of the subset (float64). The subset is every 4th line of `splits/acdc_train.txt` (300 images). The saved
statistics are re-checked by a verification pass before they are published as `bn_stats.pt`.

```bash
python -X utf8 scripts/adapt_bn.py --config configs/adapt_bn_exact.yaml --method exact --check-determinism   # optional, ~3 min
python -X utf8 scripts/adapt_bn.py --config configs/adapt_bn_exact.yaml --method exact                      # ~17 min on RTX 3050
python -X utf8 scripts/eval_model.py --config configs/eval_b1x_adabn_exact_acdc_valid.yaml --dataset acdc_valid
```

The adaptation scripts write to fixed folders under `runs/bn_stats/` and refuse to overwrite existing outputs;
delete the folder yourself to repeat a run.

ACDC validation results (mIoU %, fog / night / rain / snow, pixel accuracy %):

| Method | Total mIoU | fog | night | rain | snow | pixel acc |
|---|---|---|---|---|---|---|
| B0 | 25.35 | 25.42 | 11.18 | 32.74 | 25.08 | 60.50 |
| B1 momentum | 29.78 | 27.41 | 10.30 | 40.92 | 30.71 | 64.23 |
| B1 pooled1 | 24.26 | 19.72 | 9.96 | 34.34 | 25.42 | 58.15 |
| **B1 exact (main)** | **28.79** | 26.89 | 14.12 | 36.89 | 28.40 | 63.94 |

Per-condition means are over 19 classes. Night validation images come from a single recording, and several classes
have very few labelled pixels in some conditions, so per-condition and per-class numbers are noisy. The three B1
variants differ by up to about 5.5 mIoU points in total, so the result depends on how the statistics are estimated.

## 8. Protocol in brief

Full rules and the line-level sources are in [docs/protocol.md](docs/protocol.md). In short: RGB, divide by 255,
normalise with the Cityscapes mean/std of the original configuration, ignore label 255, 19 classes; evaluation is
single-scale and uses the same resolution for every method; a confusion matrix is accumulated over the whole split
and IoU/mIoU are computed from it; color jitter is off by default.

`third_party_ref/` (referred to by file and line number in `docs/protocol.md` and in comments) is a local, git-ignored
copy of files from CoinCheung/BiSeNet used to cross-check source line numbers; the commit it was copied from was not
recorded, and it is not needed to run anything.

## 9. Rules for working in this repository

- Do not commit data, checkpoints or `runs/` (they are git-ignored). Never put credentials of any dataset site in code,
  notebooks, configs or logs.
- Every run has a YAML config (copied into its `runs/` folder with the log and `metrics.json`) and a fixed seed.
- Choose designs and hyper-parameters on the ACDC validation split only. The ACDC test set is evaluated once, at the end.
- Do not edit `splits/` or `docs/protocol.md` without telling the data owner; shared files change through pull requests.

## 10. Colab recipe (UNTESTED: not yet run on a real Colab session)

```python
# Colab cell 1: mount Drive and get the code
from google.colab import drive
drive.mount('/content/drive')
```

```bash
%%bash
# Colab cell 2: the %%bash magic must be the first line, so that `cd` persists between the lines below.
# Adjust the Drive folder to where your archives are.
git clone <URL of this repository> /content/repo && cd /content/repo
mkdir -p /content/data/acdc_trainval_dev /content/data/cityscapes
unzip -q /content/drive/MyDrive/DL-Assignment-261/acdc_trainval_dev.zip -d /content/data/acdc_trainval_dev
unzip -q /content/drive/MyDrive/DL-Assignment-261/cityscapes_val.zip   -d /content/data/cityscapes
cp configs/paths_colab.yaml configs/paths_local.yaml      # the scripts read paths_local.yaml
mkdir -p pretrained
wget -O pretrained/model_final_v2_city.pth https://github.com/CoinCheung/BiSeNet/releases/download/0.1.0/model_final_v2_city.pth
sha256sum pretrained/model_final_v2_city.pth              # must print 8eb11fd679610d892ccbbd777c5e9338ce0aa9ece70f8f420532eb4cbe242b80
pip install -r requirements.txt                           # lower bounds only (no upper bounds), so an existing torch that meets them should be kept; opencv-python-headless may be installed next to Colab's opencv-python (both NOT yet checked on real Colab)
python -X utf8 -m pytest -q
python -X utf8 scripts/check_checkpoint.py                # also needs data_sample/ (see section 3)
```

The two archives `acdc_trainval_dev.zip` and `cityscapes_val.zip` are sub-archives that you create once on a machine
that holds the original archives and copy to Drive.

- `acdc_trainval_dev.zip`: made by `scripts/pack_subsets.py --dataset acdc` (section 3, used on a local machine).
- `cityscapes_val.zip`: made by `python -X utf8 scripts/pack_subsets.py --dataset cityscapes` on a machine with the extracted
  Cityscapes folders (section 3 describes it and the checks that were run: 1,000 entries, 1,191,016,726 bytes, sha256
  `f1bb82b0716110a6f200bff1d53630fef34fcc50ad219fe745ec62ec5a8832c7`). After copying it from Drive, compare the hash with `sha256sum` or `Get-FileHash` as shown there. Unzipping into
  `/content/data/cityscapes` on a real Colab session is **not yet checked**.

`requirements.txt` installs `opencv-python-headless`, which may coexist with the `opencv-python` that Colab already has
(not checked).
`configs/paths_colab.yaml` holds proposed Colab paths that are not yet verified. Expect differences from the numbers in
this file on a T4 (different GPU, different PyTorch build); the measurements here are from an RTX 3050 Laptop GPU.

## 11. Acknowledgements and licenses

- **BiSeNetV2 code**: `src/models/bisenetv2.py` is vendored without modification from
  [CoinCheung/BiSeNet](https://github.com/CoinCheung/BiSeNet) (MIT License, Copyright (c) 2018 CoinCheung). The licence
  text is kept in `src/models/LICENSE_CoinCheung_BiSeNet.txt`. The Cityscapes label table in
  `src/data/cityscapes_labels.py` is copied from the same repository (which took it from the official Cityscapes
  scripts) and carries the same notice in its header. Pre-trained weights are the ones released by that project.
- **Data**: Cityscapes and ACDC are non-commercial research datasets. They are not redistributed here; each user must
  register on the official sites and accept the licenses. Cite the original papers when reporting results.
