import os
import torch
import torch.distributed as dist
from torch.utils.data import IterableDataset, get_worker_info

from drugs_shard_pipeline.common import DRUGS_NORMALIZER, safe_torch_load, assert_sample_finite


class DrugsShardIterableDataset(IterableDataset):
    """
    Stream GEOM-DRUGS samples from .pt shards.

    Each yielded sample preserves the collate interface:
        coord, mol, normalizer, smi, conf_idx, eig_vals
    """

    def __init__(
        self,
        shard_root: str,
        mode: str = "train",
        n_eigenfuncs: int = 32,
        shuffle_shards: bool = True,
        shuffle_within_shard: bool = True,
        seed: int = 42,
        nsamples: int | None = None,
        check_finite: bool = True,
        **kwargs,
    ):
        super().__init__()

        assert mode in ["train", "val", "test"], mode
        self.shard_root = shard_root
        self.mode = mode
        self.n_eigenfuncs = n_eigenfuncs
        self.shuffle_shards = shuffle_shards
        self.shuffle_within_shard = shuffle_within_shard
        self.seed = seed
        self.nsamples = nsamples
        self.check_finite = check_finite

        if self.shard_root is None:
            raise ValueError("shard_root is required for DrugsShardIterableDataset")

        self.shard_dir = os.path.join(self.shard_root, self.mode)
        self.meta_path = os.path.join(self.shard_dir, "meta.pt")

        if not os.path.exists(self.meta_path):
            raise FileNotFoundError(f"meta.pt not found: {self.meta_path}")

        self.meta = safe_torch_load(self.meta_path)
        self.normalizer = self.meta.get("normalizer", DRUGS_NORMALIZER).float()

        self.shard_paths = [
            os.path.join(self.shard_dir, item["path"])
            for item in self.meta["shards"]
        ]

        if len(self.shard_paths) == 0:
            raise RuntimeError(f"No shard files found in {self.shard_dir}")

        self.num_samples = int(self.meta["num_samples"])
        if self.nsamples is not None:
            self.num_samples = min(int(self.nsamples), self.num_samples)

        print("=" * 80)
        print("[DrugsShardIterableDataset: QM9-aligned]")
        print(f"mode:          {self.mode}")
        print(f"shard_root:    {self.shard_root}")
        print(f"num_shards:    {len(self.shard_paths)}")
        print(f"num_samples:   {self.num_samples}")
        print(f"n_eigenfuncs:  {self.n_eigenfuncs}")
        print(f"meta version:   {self.meta.get('version', 'unknown')}")
        print(f"normalizer:    {self.normalizer}")
        print("=" * 80)

    def __len__(self):
        return self.num_samples

    @staticmethod
    def _ddp_info():
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def _worker_info(self):
        worker = get_worker_info()
        if worker is None:
            return 0, 1, self.seed
        return worker.id, worker.num_workers, torch.initial_seed() % (2**32)

    def _format_sample(self, sample: dict):
        coord = sample["coord"].float()
        eig_vals = sample["eig_vals"].float()

        # Do not reshape/pad here. The shard must already be produced by the aligned builder.
        # Reshaping or zero-fallback here would hide preprocessing bugs.
        if self.check_finite:
            assert_sample_finite(coord, eig_vals, filename=sample.get("filename", ""))

        mol = sample.get("mol", None)
        smi = sample.get("smi", None)
        conf_idx = sample.get("conf_idx", None)

        return coord, mol, self.normalizer, smi, conf_idx, eig_vals

    def __iter__(self):
        worker_id, num_workers, worker_seed = self._worker_info()
        rank, world_size = self._ddp_info()

        # Split by DDP rank first.
        paths = self.shard_paths[rank::world_size]

        # Split by dataloader worker inside each rank.
        paths = paths[worker_id::num_workers]

        generator = torch.Generator()
        generator.manual_seed(worker_seed)

        if self.mode == "train" and self.shuffle_shards:
            perm = torch.randperm(len(paths), generator=generator).tolist()
            paths = [paths[i] for i in perm]

        yielded = 0

        for shard_path in paths:
            shard = safe_torch_load(shard_path)

            indices = list(range(len(shard)))
            if self.mode == "train" and self.shuffle_within_shard:
                perm = torch.randperm(len(indices), generator=generator).tolist()
                indices = [indices[i] for i in perm]

            for idx in indices:
                if self.nsamples is not None and yielded >= self.nsamples:
                    return

                yield self._format_sample(shard[idx])
                yielded += 1

            del shard
