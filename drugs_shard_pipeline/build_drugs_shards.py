import os
import gc
import pickle
import argparse
from typing import Optional

import torch
from tqdm import tqdm

from drugs_shard_pipeline.common import (
    DRUGS_NORMALIZER,
    get_subdir,
    make_coord_from_item_qm9_aligned,
    assert_sample_finite,
)


def collect_files(
    data_root: str,
    mode: str,
    max_confs: int = 10,
    n_molecules: Optional[int] = None,
):

    src_dir = os.path.join(data_root, get_subdir(mode))

    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    files = []

    if n_molecules is not None:
        unique_mols = set()

        for fn in os.listdir(src_dir):
            if fn.endswith(".pkl"):
                fn_tag = fn.replace(".pkl", "").split("_")[-2]
                unique_mols.add(fn_tag)

        unique_mols = sorted(list(unique_mols))
        n_molecules = min(n_molecules, len(unique_mols))
        selected_mols = set(unique_mols[:n_molecules])

        for fn in os.listdir(src_dir):
            if not fn.endswith(".pkl"):
                continue

            fn_tag = fn.replace(".pkl", "").split("_")[-2]
            conf_idx = int(fn.split(".")[-2].split("_")[-1])

            # Keep test behavior consistent with the original dataset.
            if fn_tag in selected_mols and (conf_idx < max_confs or mode == "test"):
                files.append(fn)

    else:
        for fn in os.listdir(src_dir):
            if not fn.endswith(".pkl"):
                continue

            conf_idx = int(fn.split(".")[-2].split("_")[-1])

            if conf_idx < max_confs or mode == "test":
                files.append(fn)

    files.sort()
    return src_dir, files


def process_file(
    src_path: str,
    filename: str,
    n_eigenfuncs: int,
    save_mol: bool,
):
    with open(src_path, "rb") as f:
        item = pickle.load(f)

    coord, eig_vals, num_nodes = make_coord_from_item_qm9_aligned(
        item=item,
        n_eigenfuncs=n_eigenfuncs,
        normalizer=DRUGS_NORMALIZER,
    )

    assert_sample_finite(coord, eig_vals, filename=filename)

    conf_idx = filename.split(".")[-2].split("_")[-1]
    mol_id = filename.replace(".pkl", "").split("_")[-2]

    sample = {
        "coord": coord,
        "eig_vals": eig_vals,
        "num_nodes": num_nodes,
        "conf_idx": str(conf_idx),
        "mol_id": str(mol_id),
        "smi": item.get("smi", None),
        "filename": filename,
    }

    # Training does not use mol. Validation with online_sample=True needs mol.
    if save_mol:
        sample["mol"] = item.get("mol", None)

    return sample


def save_shard(shard, out_dir: str, shard_id: int):
    shard_path = os.path.join(out_dir, f"shard_{shard_id:06d}.pt")
    torch.save(shard, shard_path, pickle_protocol=4)
    return shard_path


def build_shards(
    data_root: str,
    out_root: str,
    custom_src: str,
    mode: str,
    n_eigenfuncs: int = 32,
    max_confs: int = 20,
    shard_size: int = 5000,
    n_molecules: Optional[int] = None,
    save_mol: bool = False,
):
    assert mode in ["train", "val", "test"], mode

    src_dir, files = collect_files(
        data_root=data_root,
        mode=mode,
        max_confs=max_confs,
        n_molecules=n_molecules,
    )
    if custom_src is not None:
        src_dir = custom_src
    else:
        src_dir = os.path.join(data_root, get_subdir(mode))

    out_dir = os.path.join(out_root, mode)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80)
    print("[Build GEOM-DRUGS shards: QM9-aligned]")
    print(f"mode:          {mode}")
    print(f"source dir:    {src_dir}")
    print(f"output dir:    {out_dir}")
    print(f"num files:     {len(files)}")
    print(f"n_eigenfuncs:  {n_eigenfuncs}")
    print(f"max_confs:     {max_confs}")
    print(f"shard_size:    {shard_size}")
    print(f"n_molecules:   {n_molecules}")
    print(f"save_mol:      {save_mol}")
    print("=" * 80)

    meta = {
        "version": "qm9-aligned",
        "mode": mode,
        "data_root": data_root,
        "src_dir": src_dir,
        "out_dir": out_dir,
        "n_eigenfuncs": n_eigenfuncs,
        "max_confs": max_confs,
        "shard_size": shard_size,
        "normalizer": DRUGS_NORMALIZER,
        "save_mol": save_mol,
        "num_samples": 0,
        "num_failed": 0,
        "failed_files": [],
        "shards": [],
    }

    shard = []
    shard_id = 0

    for fn in tqdm(files, desc=f"building {mode} shards"):
        src_path = os.path.join(src_dir, fn)

        try:
            sample = process_file(
                src_path=src_path,
                filename=fn,
                n_eigenfuncs=n_eigenfuncs,
                save_mol=save_mol,
            )

            shard.append(sample)
            meta["num_samples"] += 1

            if len(shard) >= shard_size:
                shard_path = save_shard(shard, out_dir, shard_id)
                meta["shards"].append(
                    {
                        "path": os.path.basename(shard_path),
                        "num_samples": len(shard),
                    }
                )

                shard.clear()
                shard_id += 1
                gc.collect()

        except Exception as exc:
            meta["num_failed"] += 1
            meta["failed_files"].append(
                {
                    "file": fn,
                    "error": repr(exc),
                }
            )
            print(f"[WARN] failed to process {src_path}: {repr(exc)}")

    if len(shard) > 0:
        shard_path = save_shard(shard, out_dir, shard_id)
        meta["shards"].append(
            {
                "path": os.path.basename(shard_path),
                "num_samples": len(shard),
            }
        )
        shard.clear()
        gc.collect()

    meta_path = os.path.join(out_dir, "meta.pt")
    torch.save(meta, meta_path, pickle_protocol=4)

    print("=" * 80)
    print("Done.")
    print(f"mode:        {mode}")
    print(f"samples:     {meta['num_samples']}")
    print(f"failed:      {meta['num_failed']}")
    print(f"num shards:  {len(meta['shards'])}")
    print(f"meta path:   {meta_path}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--custom_src", type=str, default=None, help="Custom full source directory path, e.g. processed_drugs/test_1000")
    parser.add_argument("--mode", type=str, choices=["train", "val", "test"], required=True)
    parser.add_argument("--n-eigenfuncs", type=int, default=32)
    parser.add_argument("--max-confs", type=int, default=10000)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--n-molecules", type=int, default=1000)
    parser.add_argument("--save-mol", action="store_true")
    args = parser.parse_args()

    build_shards(
        data_root=args.data_root,
        out_root=args.out_root,
        custom_src=args.custom_src,
        mode=args.mode,
        n_eigenfuncs=args.n_eigenfuncs,
        max_confs=args.max_confs,
        shard_size=args.shard_size,
        n_molecules=args.n_molecules,
        save_mol=args.save_mol,
    )


if __name__ == "__main__":
    main()
