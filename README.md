# BIF: Scalable Molecular Conformer Generation

Reference implementation of BIF for molecular conformer generation. The repository contains data preparation, training, evaluation, and GEOM-DRUGS shard utilities.

## Contents

- `builders/`, `datasets/`, `models/`, `utils/`: model and data code
- `configs/`: training and evaluation configurations
- `scripts/`: preparation, training, and evaluation entry points
- `drugs_shard_pipeline/`: GEOM-DRUGS shard preparation and evaluation
- `environment/requirements.txt`: Python dependencies
- `checkpoints/`: checkpoint download location; binaries are excluded from Git

## Installation

The original environment uses Python 3.10, PyTorch 2.1, and CUDA 12.2. Install PyTorch for your platform, then run:

```bash
pip install -r environment/requirements.txt
```

`conda_env.txt` records the original Linux Conda environment and may require platform-specific adjustments.

## Data preparation

Place raw GEOM data under `data/rdkit_folder/<dataset>/` and prepare a split:

```bash
python scripts/prepare_data.py --dataset qm9 --mode train --max_confs 10
python scripts/prepare_data.py --dataset drugs --mode train --max_confs 20
```

Set `data_config.path` and other data paths in the selected configuration to your local dataset locations.

## Training

```bash
python scripts/train_bif.py --task_config configs/qm9_pio.yaml
python scripts/train_bif.py --task_config configs/drugs_pio.yaml
```

For large GEOM-DRUGS datasets, build shards as described in [the shard pipeline guide](drugs_shard_pipeline/README.md), then run:

```bash
python scripts/train_drugs_shards.py --task_config drugs_shard_pipeline/drugs_pio_shard_example.yaml
```

## Evaluation

The supplied `model_drugs.ckpt` belongs at `checkpoints/model_drugs.ckpt`. It is intended for a separate Zenodo deposit and is not tracked in Git. See [checkpoint details](checkpoints/README.md).

```bash
python scripts/evaluate_bif.py --task_config configs/test_drugs_xl.yaml
python scripts/evaluate_drugs_shards.py --config drugs_shard_pipeline/test_drugs_shards_pio.yaml
```

Both examples require the corresponding GEOM data or prebuilt shards. `configs/test_qm9.yaml` is an example for a separate QM9 checkpoint, which is not included.

## Publication metadata

Authors, manuscript citation, license, GitHub repository URL, and Zenodo DOI must be supplied before public release.
