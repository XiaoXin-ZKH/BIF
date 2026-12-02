# GEOM-DRUGS shard pipeline

Build shards from prepared GEOM-DRUGS data. Raw records must contain `eig_vals`; the builder reports and skips records without them. Rebuild shards created with older preprocessing code.

## Build training and validation shards

Run from the repository root after preparing `data/processed_drugs`:

```bash
python -m drugs_shard_pipeline.build_drugs_shards \
  --data-root data/processed_drugs \
  --out-root data/geom_drugs_shards \
  --mode train --n-eigenfuncs 32 --max-confs 20 --shard-size 5000

python -m drugs_shard_pipeline.build_drugs_shards \
  --data-root data/processed_drugs \
  --out-root data/geom_drugs_shards \
  --mode val --n-eigenfuncs 32 --max-confs 20 --shard-size 5000 --save-mol
```

Validation needs `mol` when `online_sample=True`. Adjust paths, worker counts, and batch sizes in `drugs_pio_shard_example.yaml` for your system.

## Train and evaluate

```bash
python scripts/train_drugs_shards.py --task_config drugs_shard_pipeline/drugs_pio_shard_example.yaml
python scripts/evaluate_drugs_shards.py --config drugs_shard_pipeline/test_drugs_shards_pio.yaml
```

Evaluation requires the corresponding test shards and `checkpoints/model_drugs.ckpt`.
