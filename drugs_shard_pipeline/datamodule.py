import os
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader

from drugs_shard_pipeline.dataset import DrugsShardIterableDataset


def cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def cfg_to_dict(cfg):
    if cfg is None:
        return {}
    try:
        return dict(cfg)
    except Exception:
        return {}


def first_not_none(*values):
    for v in values:
        if v is not None:
            return v
    return None


def mol_collate_fn(batch):
    """
    Matches the original builders.mol_collate_fn contract:
        coords, mols, normalizer, smiles, conf_indices, eig_vals = zip(*batch)
    Returns the exact 8-item batch expected by BIF.training_step:
        padded_coords, mask, mols, normalizer, smiles, conf_indices, num_atoms, eig_vals
    """
    coords, mols, normalizer, smiles, conf_indices, eig_vals = zip(*batch)

    n_samples = len(coords)
    coord_dim = coords[0].shape[1]
    max_num_atoms = max(coord.shape[0] for coord in coords)

    padded_coords = torch.zeros(n_samples, max_num_atoms, coord_dim)
    mask = torch.zeros(n_samples, max_num_atoms)
    num_atoms = []

    for i, coord in enumerate(coords):
        padded_coords[i, : coord.shape[0], :] = coord
        mask[i, : coord.shape[0]] = 1
        num_atoms.append(coord.shape[0])

    eig_vals = torch.stack([ev.float() for ev in eig_vals], dim=0)

    if not torch.isfinite(padded_coords).all():
        raise RuntimeError("Non-finite padded_coords detected in mol_collate_fn")

    if not torch.isfinite(eig_vals).all():
        raise RuntimeError("Non-finite eig_vals detected in mol_collate_fn")

    return padded_coords, mask, mols, normalizer[0], smiles, conf_indices, num_atoms, eig_vals


class DrugsShardDataModule(pl.LightningDataModule):
    def __init__(self, train_loader, val_loader=None, test_loader=None):
        super().__init__()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader

    def test_dataloader(self):
        return self.test_loader


def _make_loader(dataset, config, default_drop_last: bool):
    batch_size = int(cfg_get(config, "batch_size", os.environ.get("DRUGS_BATCH_SIZE", 32)))
    num_workers = int(cfg_get(config, "num_workers", os.environ.get("DRUGS_NUM_WORKERS", 4)))
    pin_memory = bool(cfg_get(config, "pin_memory", True))
    persistent_workers = bool(cfg_get(config, "persistent_workers", True))
    prefetch_factor = int(cfg_get(config, "prefetch_factor", os.environ.get("DRUGS_PREFETCH_FACTOR", 2)))
    drop_last = bool(cfg_get(config, "drop_last", default_drop_last))

    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": False,  # IterableDataset handles shuffling internally.
        "num_workers": num_workers,
        "drop_last": drop_last,
        "pin_memory": pin_memory,
        "collate_fn": mol_collate_fn,
    }

    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor
    else:
        loader_kwargs["persistent_workers"] = False

    return DataLoader(**loader_kwargs)


def build_drugs_shard_datamodule(data_config, verbose: bool = True):
    base = cfg_to_dict(data_config)
    train_set_config = {
        **base,
        **cfg_to_dict(cfg_get(data_config, "train_set_config", {})),
    }
    val_set_config = {
        **base,
        **cfg_to_dict(cfg_get(data_config, "val_set_config", {})),
    }

    for d in (train_set_config, val_set_config):
        d.pop("train_set_config", None)
        d.pop("val_set_config", None)

    env_shard_root = os.environ.get("DRUGS_SHARD_ROOT", None)
    shard_root = first_not_none(
        env_shard_root,
        cfg_get(data_config, "shard_root", None),
        cfg_get(train_set_config, "shard_root", None),
        cfg_get(val_set_config, "shard_root", None),
    )

    if shard_root is None:
        raise ValueError(
            "Missing shard_root for drugs shard training. Set DRUGS_SHARD_ROOT "
            "or add data_config.shard_root to the YAML."
        )

    train_dataset = DrugsShardIterableDataset(
        shard_root=cfg_get(train_set_config, "shard_root", shard_root),
        mode=cfg_get(train_set_config, "mode", "train"),
        n_eigenfuncs=int(cfg_get(train_set_config, "n_eigenfuncs", 32)),
        shuffle_shards=bool(cfg_get(train_set_config, "shuffle_shards", True)),
        shuffle_within_shard=bool(cfg_get(train_set_config, "shuffle_within_shard", True)),
        seed=int(cfg_get(train_set_config, "seed", 42)),
        nsamples=cfg_get(train_set_config, "nsamples", None),
        check_finite=bool(cfg_get(train_set_config, "check_finite", True)),
    )

    val_dataset = DrugsShardIterableDataset(
        shard_root=cfg_get(val_set_config, "shard_root", shard_root),
        mode=cfg_get(val_set_config, "mode", "val"),
        n_eigenfuncs=int(cfg_get(val_set_config, "n_eigenfuncs", 32)),
        shuffle_shards=False,
        shuffle_within_shard=False,
        seed=int(cfg_get(val_set_config, "seed", 42)),
        nsamples=cfg_get(val_set_config, "nsamples", None),
        check_finite=bool(cfg_get(val_set_config, "check_finite", True)),
    )

    train_loader = _make_loader(train_dataset, train_set_config, default_drop_last=True)
    val_loader = _make_loader(val_dataset, val_set_config, default_drop_last=False)

    if verbose:
        print("=" * 80)
        print("[Drugs shard datamodule: QM9-aligned]")
        print(f"resolved shard_root: {shard_root}")
        print("train_set_config:")
        for k, v in sorted(train_set_config.items()):
            print(f"  {k}: {v}")
        print("val_set_config:")
        for k, v in sorted(val_set_config.items()):
            print(f"  {k}: {v}")
        print("=" * 80)

    return DrugsShardDataModule(train_loader=train_loader, val_loader=val_loader)
