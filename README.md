# HABShield

**A benchmark for disentangling foundation-model transfer in satellite-based Harmful Algal Bloom (HAB) detection.**

HABShield converts a decade (2016–2024) of MODIS ocean-color retrievals and *in-situ*
bloom observations along the Florida coast into a fixed-split classification benchmark,
and provides a reproducible harness for evaluating convolutional, transformer, and
remote-sensing **foundation-model (FM)** backbones under a common temporal-CV protocol.

This repository accompanies our paper:

> **HABShield: Disentangling Foundation-Model Transfer for Harmful Algal Bloom Detection.**
> Aon Safdar, Jiaying Guo, Shen Wang, Mohamed Saadeldin. University College Dublin.
> *Brazilian Conference on Intelligent Systems (BRACIS), 2026.*

## What's in the benchmark

- **Task.** Binary HAB detection from 10-channel MODIS ocean-color datacubes
  (Rrs bands, derived products, and GEBCO bathymetry) over ~100×100 patches at ~1 km/px.
- **Evaluation protocol.** Date-based **nested cross-validation** with three outer
  expanding-window folds (held-out periods ≥2018, ≥2019, ≥2021) and a stratified
  2-fold inner split, avoiding the temporal leakage that random sample-level splits incur.
  Primary metrics are threshold-free **AUROC** and **AUPRC**.
- **Models.** A unified `backbone + LSTM` pipeline supporting:
  - CNN/ViT baselines via `timm` (ResNet, ConvNeXt, ViT, DINO ViT);
  - the original **HABNet** architecture;
  - RS foundation models — **Panopticon** (per-channel wavelength conditioning) and
    **Granite-Ocean** — through dedicated channel interfaces (native multi-channel,
    10→3 projection, and patch-embedding adaptation).
- **Domain-alignment framework.** A six-axis rubric (sensor domain, spectral semantics,
  channel flexibility, spatial scale, temporal compatibility, weight availability) used to
  triage which backbones are worth running, plus the channel-interface variants used to
  fairly adapt each FM to the 10-channel input.

## Repository structure

```plaintext
HABShield/
├── README.md
├── environment.yml                 # conda environment
├── multi_fold_evaluation.py        # main entry point (train + nested-CV evaluation)
├── ensemble_predict.py             # ensembling / inference over trained folds
├── configs/
│   └── habnet_config.py            # experiment configuration
├── data/
│   ├── Datacube_README.md          # data sources & preprocessing description
│   ├── habsos/                     # ground-truth HAB labels + preprocessing
│   ├── gebco/                      # bathymetry for the study region
│   └── splits/                     # fixed nested-CV split definitions (CSV)
├── src/
│   ├── datasets/hab_dataset.py     # datacube loading, preprocessing, feature engineering
│   ├── evaluators/                 # base / multifold / nested-CV evaluators
│   ├── models/
│   │   ├── Trainer.py              # training framework
│   │   ├── habnet.py
│   │   ├── pretrained_cnn_lstm_single.py   # timm backbone + LSTM
│   │   ├── panopticon_backbone.py          # Panopticon FM interface
│   │   └── granite_ocean_backbone.py       # Granite-Ocean FM interface
│   └── utils/
├── scripts/
│   ├── multifold_data_split.py     # build / load temporal splits
│   ├── habnet/build_datacube.py    # build datacubes
│   └── run_*.slurm                 # SLURM launchers for each backbone / ablation
└── notebooks/                      # data exploration
```

## Installation

```bash
git clone https://github.com/aonsafdar/HABShield.git
cd HABShield

conda env create -f environment.yml
conda activate habshield
```

Foundation-model backbones additionally require their upstream packages/checkpoints
(e.g. Panopticon, Granite-Ocean). See the comments in the corresponding
`src/models/*_backbone.py` and `scripts/run_*.slurm` files.

## Data

The fixed cross-validation **split definitions**, ground-truth labels, and bathymetry are
included in `data/`. The per-sample **datacubes** (6,681 `.npy` files, ~29 GB) are hosted
separately:

1. Download `datacubes_habnet_day10_2016_2024/` from Google Drive:
   <https://drive.google.com/file/d/1oTpdKd0ET-rK_kqTBBmPWzZv2I4aWkBM/view?usp=drive_link>
2. Decompress into `data/datacubes_habnet_day10_2016_2024/`.

## Usage

Run the baseline HABNet / a `timm` backbone with nested-CV evaluation:

```bash
python multi_fold_evaluation.py --backbone vit_base_patch16_224
```

Run a foundation-model backbone, e.g. Panopticon:

```bash
python multi_fold_evaluation.py --backbone panopticon
```

On an HPC cluster, the `scripts/run_*.slurm` launchers reproduce the paper's experiments
(sweep over all backbones, the Panopticon channel/wavelength ablations, DINOv2 channel
interfaces, full fine-tuning, and the original-HABNet reproduction). Adjust the SLURM
headers and the `HAB_ROOT`/env paths at the top of each script for your environment.

Results (mean ± std AUROC/AUPRC across the three outer test folds) are written to
`output/evaluation/`.

## Citation

```bibtex
@inproceedings{safdar2026habshield,
  author    = {Safdar, Aon and Guo, Jiaying and Wang, Shen and Saadeldin, Mohamed},
  title     = {{HABShield}: Disentangling Foundation-Model Transfer for Harmful Algal Bloom Detection},
  booktitle = {Brazilian Conference on Intelligent Systems (BRACIS)},
  year      = {2026}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
