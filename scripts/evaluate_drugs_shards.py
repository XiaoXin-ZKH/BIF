#!/usr/bin/env python3
"""
Evaluate a pretrained BIF checkpoint on prebuilt GEOM-DRUGS test shards.

This script intentionally uses trainer.validate(...), not trainer.test(...),
because the existing BIF evaluation logic is implemented through validation_step
in the supplied evaluate_bif.py workflow. The loaded dataset is the test split:
    <shard_root>/test/
which was built from the original:
    <data_root>/test_1000/

Usage:
    python scripts/evaluate_drugs_shards.py --config configs/test_drugs_shards.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any
from datetime import datetime

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
print(f"[INFO] Working directory: {PROJECT_ROOT}")

import numpy as np
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.callbacks.progress.tqdm_progress import TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from drugs_shard_pipeline.common import safe_torch_load
from drugs_shard_pipeline.dataset import DrugsShardIterableDataset
from drugs_shard_pipeline.datamodule import mol_collate_fn
from utils.modelrunner import modelrunner
from types import MethodType


torch.set_float32_matmul_precision("medium")


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Read a key from either a plain dictionary or an OmegaConf object."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def as_bool(value: Any) -> bool:
    """Avoid Python's bool('false') == True behavior for environment/YAML strings."""
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"1", "true", "yes", "y", "on"}:
            return True
        if value in {"0", "false", "no", "n", "off"}:
            return False
        raise ValueError(f"Cannot interpret {value!r} as a boolean.")
    return bool(value)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EvaluationTimingCallback(Callback):
    """Report wall-clock time for the validation-based test run."""

    def __init__(self) -> None:
        super().__init__()
        self._start_time: float | None = None

    def on_validation_start(self, trainer, pl_module) -> None:
        self._start_time = time.time()
        print("[INFO] Test evaluation started.")

    def on_validation_end(self, trainer, pl_module) -> None:
        if self._start_time is not None:
            elapsed = time.time() - self._start_time
            print(f"[INFO] Test evaluation finished in {elapsed:.2f} seconds.")

class TrainTimeCallback(Callback):
    def __init__(self):
        self.start_time = None
        self.start_datetime = None

    def on_validation_start(self, trainer, pl_module):
        # Record only; do not print
        self.start_time = time.time()
        self.start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def on_validation_end(self, trainer, pl_module):
        # Print all timing information once training ends
        end_time = time.time()
        end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        total_seconds = round(end_time - self.start_time, 2)

        print("\n" + "="*60)
        print(f"Training start time:{self.start_datetime}")
        print(f"Training end time:{end_datetime}")
        print(f"Total training time: {total_seconds} seconds")
        print("="*60 + "\n")

class SamplingOnlyTimingCallback(Callback):
    """
    Track the following throughout validation/test:
    1. Number of unique molecules (by SMILES)
    2. Number of input reference conformations
    3. Number of generated conformations
    4. GPU inference time for self.sampling(...) only
    """

    def on_validation_start(self, trainer, pl_module):
        pl_module._sampling_timing_active = True
        pl_module._sampling_total_time = 0.0
        pl_module._reference_conformer_count = 0
        pl_module._generated_conformer_count = 0
        pl_module._unique_smiles = set()

        print("\n[SamplingTimer] start timing sampling only")

    def on_validation_batch_start(
        self,
        trainer,
        pl_module,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        # Current BIF batch format:
        # batch, mask, mols, normalizer, smiles, conf_indices, num_atoms, eig_vals
        if not getattr(pl_module, "online_sample", False):
            return

        smiles = batch[4]

        pl_module._reference_conformer_count += len(smiles)
        pl_module._unique_smiles.update(
            smi for smi in smiles if smi is not None
        )

    def on_validation_end(self, trainer, pl_module):
        pl_module._sampling_timing_active = False

        total_time = pl_module._sampling_total_time
        num_molecules = len(pl_module._unique_smiles)
        num_reference_confs = pl_module._reference_conformer_count
        num_generated_confs = pl_module._generated_conformer_count

        avg_time = (
            total_time / num_generated_confs
            if num_generated_confs > 0
            else float("nan")
        )

        print("\n" + "=" * 80)
        print("[Sampling-only test summary]")
        print(f"Test molecules (unique SMILES): {num_molecules}")
        print(f"Test reference conformations:           {num_reference_confs}")
        print(f"Generated conformations:               {num_generated_confs}")
        print(f"Total sampling time (seconds):   {total_time:.6f}")
        print(f"Average time per generated conformation (seconds): {avg_time:.6f}")
        print("=" * 80 + "\n")


def install_sampling_timer(bif):
    """
    Dynamically wrap sampling() on the loaded model returned by modelrunner().
    The checkpoint does not need the modified BIF source file.
    """

    original_sampling = bif.sampling

    def timed_sampling(self, *args, **kwargs):
        # Time only the validation/test phase.
        if not getattr(self, "_sampling_timing_active", False):
            return original_sampling(*args, **kwargs)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        start_time = time.perf_counter()

        result = original_sampling(*args, **kwargs)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        self._sampling_total_time += time.perf_counter() - start_time

        # sampling() returns [batch_size, num_atoms, 3].
        # BIF validation_step duplicates the input,
        # so this is usually twice the number of reference conformations.
        if torch.is_tensor(result):
            self._generated_conformer_count += int(result.shape[0])

        return result

    bif.sampling = MethodType(timed_sampling, bif)


def merged_test_config(data_config):
    """
    Merge general data_config values with test_set_config values.

    The test_set_config has higher priority. This is intentionally distinct from
    the old val_set_config convention: the script loads only test shards.
    """
    test_set_config = cfg_get(data_config, "test_set_config", None)
    if test_set_config is None:
        raise ValueError(
            "data_config.test_set_config is required. "
            "Set mode: test and provide shard_root."
        )
    return OmegaConf.merge(data_config, test_set_config)


def build_test_loader(task_config):
    """
    Construct exactly one deterministic DataLoader over <shard_root>/test/.

    No train/ or val/ shard is opened by this function.
    """
    data_config = task_config.data_config
    test_config = merged_test_config(data_config)

    mode = cfg_get(test_config, "mode", "test")
    if mode != "test":
        raise ValueError(
            f"test_set_config.mode must be 'test', got {mode!r}. "
            "The prebuilt test shard directory is <shard_root>/test/."
        )

    shard_root = cfg_get(test_config, "shard_root", None)
    if not shard_root:
        raise ValueError(
            "Missing shard_root. Set data_config.shard_root or "
            "data_config.test_set_config.shard_root."
        )

    shard_root = Path(str(shard_root)).expanduser()
    shard_dir = shard_root / "test"
    meta_path = shard_dir / "meta.pt"
    if not meta_path.is_file():
        raise FileNotFoundError(
            "Test shard metadata was not found:\n"
            f"  {meta_path}\n"
            "Expected a test shard directory built from the original "
            "processed_drugs/test_1000/ split."
        )

    n_eigenfuncs = int(cfg_get(test_config, "n_eigenfuncs", 32))
    meta = safe_torch_load(str(meta_path))
    meta_n_eigenfuncs = meta.get("n_eigenfuncs", None)
    if meta_n_eigenfuncs is not None and int(meta_n_eigenfuncs) != n_eigenfuncs:
        raise ValueError(
            "n_eigenfuncs mismatch between YAML and test shards: "
            f"YAML={n_eigenfuncs}, meta.pt={meta_n_eigenfuncs}. "
            "Rebuild shards or use the matching configuration."
        )

    params = task_config.model_config.params
    online_sample = as_bool(cfg_get(params, "online_sample", False))
    if online_sample and not bool(meta.get("save_mol", False)):
        raise ValueError(
            "online_sample=true requires test shards built with --save-mol, "
            "but test/meta.pt records save_mol=false or lacks this field. "
            "Rebuild the test shards with --save-mol."
        )

    dataset = DrugsShardIterableDataset(
        shard_root=str(shard_root),
        mode="test",
        n_eigenfuncs=n_eigenfuncs,
        shuffle_shards=False,
        shuffle_within_shard=False,
        seed=int(cfg_get(test_config, "seed", cfg_get(task_config, "seed", 42))),
        nsamples=cfg_get(test_config, "nsamples", None),
        check_finite=as_bool(cfg_get(test_config, "check_finite", True)),
    )

    batch_size = int(cfg_get(test_config, "batch_size", 128))
    num_workers = int(cfg_get(test_config, "num_workers", 0))
    pin_memory = as_bool(cfg_get(test_config, "pin_memory", True))
    persistent_workers = as_bool(
        cfg_get(test_config, "persistent_workers", num_workers > 0)
    )
    prefetch_factor = int(cfg_get(test_config, "prefetch_factor", 2))

    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "drop_last": False,
        "pin_memory": pin_memory,
        "collate_fn": mol_collate_fn,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor

    print("=" * 80)
    print("[Test dataset]")
    print(f"source split:        {meta.get('src_dir', '<unknown>')}")
    print(f"shard directory:     {shard_dir}")
    print(f"source mode:         {meta.get('mode', '<unknown>')}")
    print(f"number of samples:   {len(dataset)}")
    print(f"number of shards:    {len(dataset.shard_paths)}")
    print(f"n_eigenfuncs:        {n_eigenfuncs}")
    print(f"save_mol:            {meta.get('save_mol', False)}")
    print(f"batch_size:          {batch_size}")
    print(f"num_workers:         {num_workers}")
    print("=" * 80)

    return DataLoader(**loader_kwargs)


def configure_loaded_model(bif, task_config, viz_dir: str) -> None:
    """
    Apply test-time overrides after modelrunner() restores the checkpoint.
    """
    params = task_config.model_config.params
    sampling_config = cfg_get(params, "sampling_config", {})

    bif.online_sample = as_bool(
        cfg_get(params, "online_sample", getattr(bif, "online_sample", False))
    )
    bif.online_evaluation = as_bool(
        cfg_get(params, "online_evaluation", getattr(bif, "online_evaluation", False))
    )
    bif.sampling_fn = cfg_get(
        sampling_config, "sampling_fn", getattr(bif, "sampling_fn", "standard")
    )
    bif.num_timesteps_ddim = int(
        cfg_get(
            sampling_config,
            "num_timesteps_ddim",
            getattr(bif, "num_timesteps_ddim", 1000),
        )
    )

    viz_path = Path(viz_dir)
    viz_path.mkdir(parents=True, exist_ok=True)
    bif.viz_dir = str(viz_path)
    bif.opt = task_config

    print("=" * 80)
    print("[Checkpoint and evaluation overrides]")
    print(f"online_sample:        {bif.online_sample}")
    print(f"online_evaluation:    {bif.online_evaluation}")
    print(f"sampling_fn:          {bif.sampling_fn}")
    print(f"num_timesteps_ddim:   {bif.num_timesteps_ddim}")
    print(f"viz_dir:              {bif.viz_dir}")
    print("=" * 80)


def json_safe(value: Any) -> Any:
    """Convert Lightning metrics to values that can be printed as JSON."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.tolist()
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def build_trainer(task_config):
    test_options = cfg_get(task_config, "test", {})
    accelerator = cfg_get(
        test_options, "accelerator", os.environ.get("DRUGS_ACCELERATOR", "gpu")
    )
    devices = cfg_get(
        test_options, "devices", int(os.environ.get("DRUGS_DEVICES", "1"))
    )
    strategy = cfg_get(
        test_options, "strategy", os.environ.get("DRUGS_STRATEGY", "auto")
    )
    precision = cfg_get(task_config, "precision", "32-true")
    log_dir = str(cfg_get(test_options, "log_dir", "logs"))
    limit_val_batches = cfg_get(test_options, "limit_val_batches", 1.0)

    print("=" * 80)
    print("[Lightning test runner]")
    print(f"accelerator:           {accelerator}")
    print(f"devices:               {devices}")
    print(f"strategy:              {strategy}")
    print(f"precision:             {precision}")
    print(f"limit_val_batches:     {limit_val_batches}")
    print("=" * 80)

    logger = TensorBoardLogger(save_dir=log_dir, name="test_drugs_shards")
    callbacks = [
        TQDMProgressBar(refresh_rate=1),
        EvaluationTimingCallback(),
        SamplingOnlyTimingCallback(),
        TrainTimeCallback(),
    ]

    return pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        num_nodes=1,
        callbacks=callbacks,
        logger=logger,
        precision=precision,
        num_sanity_val_steps=0,
        limit_val_batches=limit_val_batches,
        enable_checkpointing=False,
        enable_model_summary=False,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a BIF checkpoint using GEOM-DRUGS test shards."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML file created for the shard-based test run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    user_config = OmegaConf.load(args.config)

    resume_path = cfg_get(user_config, "resume_from_path", None)
    if not resume_path or str(resume_path).lower() == "none":
        raise ValueError(
            "resume_from_path must point to a pretrained BIF checkpoint for testing."
        )
    if not Path(str(resume_path)).expanduser().is_file():
        raise FileNotFoundError(f"Checkpoint not found: {resume_path}")

    # modelrunner returns the model and the checkpoint's training configuration.
    bif, checkpoint_config = modelrunner(str(resume_path))
    install_sampling_timer(bif)
    # User YAML overrides only test-time options and the shard data configuration.
    task_config = OmegaConf.merge(checkpoint_config, user_config)

    seed = int(cfg_get(cfg_get(task_config, "test", {}), "seed", 42))
    seed_everything(seed)

    test_loader = build_test_loader(task_config)

    viz_dir = str(cfg_get(cfg_get(task_config, "test", {}), "viz_dir", "artifacts/viz_test_drugs"))
    configure_loaded_model(bif, task_config, viz_dir=viz_dir)

    trainer = build_trainer(task_config)
    metrics = trainer.validate(bif, dataloaders=[test_loader], verbose=True)

    print("=" * 80)
    print("[Final test metrics]")
    print(json.dumps(json_safe(metrics), ensure_ascii=False, indent=2))
    print("=" * 80)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
