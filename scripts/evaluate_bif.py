import os
import sys
import shlex
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import torch

import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.progress.tqdm_progress import TQDMProgressBar

from configs.base_config import BaseConfig
from builders.builders import build_dataloader


from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from utils.modelrunner import modelrunner

from lightning.pytorch.callbacks import Callback
import time
from datetime import datetime
from types import MethodType

torch.set_float32_matmul_precision("medium")


def build_tensorboard(summary_name):
    tbp = os.environ.get("TENSORBOARD_PORT")
    command = "tensorboard --logdir {} --port {} --bind_all".format(summary_name, tbp)
    print("tensorboard dir", summary_name)

    tensorboard_process = subprocess.Popen(
        shlex.split(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=os.environ.copy(),
    )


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


def main(task_config):
    print("=====> Loaded path:", task_config.resume_from_path)
    load_ckpt_path = task_config.resume_from_path
    bif, task_config_checkpoint = modelrunner(
        load_ckpt_path
    )
    install_sampling_timer(bif)
    # Get task config from model
    task_config = OmegaConf.merge(task_config_checkpoint, task_config)
    bif.online_sample = task_config.model_config.params["online_sample"]
    bif.online_evaluation = task_config.model_config.params["online_evaluation"]
    bif.sampling_fn = task_config.model_config.params.sampling_config.sampling_fn
    bif.num_timesteps_ddim = task_config.model_config.params.sampling_config.num_timesteps_ddim

    # build data config
    data_module = build_dataloader(task_config.data_config)

    # Print the total number of validation molecules
    val_dataset = data_module.val_dataloader().dataset
    print(f"===== Total validation molecules: {len(val_dataset)} =====")

    # Print batch_size
    val_loader = data_module.val_dataloader()
    print(f"Val Dataloader batch_size: {val_loader.batch_size}")

    # Print total number of batches
    total_batches = len(val_loader)
    print(f"Val Dataloader total batches:{total_batches}")


    # build model
    task_config.model_config.params["data_type"] = task_config.data_config.data_type
    task_config.model_config.params.architecture_config.params.signal_num_channels = (
        task_config.model_config.params.input_signal_num_channels
    )
    task_config.model_config.params.architecture_config.params.proj_dim = (
        128  # We need to assign a random value here, this gets updated inside the model
    )
    task_config.model_config.params.architecture_config.params.coord_num_channels = (
        task_config.model_config.params.input_coord_num_channels
    )
    task_config.model_config.params["viz_dir"] = os.path.join("artifacts", "viz")
    ckpt_path = "artifacts"

    num_nodes = 1
    checkpoint_callback = ModelCheckpoint(
        monitor="loss/mse_epoch",
        save_last=True,
        dirpath=ckpt_path,
        filename="field_ddpm-model-best",
        save_top_k=3,
        mode="min",
    )

    bar = TQDMProgressBar(refresh_rate=1)

    time_callback = TrainTimeCallback()
    sample_time = SamplingOnlyTimingCallback()

    callback_list = [checkpoint_callback, bar, time_callback, sample_time]

    tb_logger = TensorBoardLogger("./logs/")
    build_tensorboard("./logs/")
    loggers = [tb_logger]

    trainer = pl.Trainer(

        # Single-GPU test
        # devices="1",
        # strategy="auto",

        devices="auto",
        strategy="ddp_find_unused_parameters_true",

        num_nodes=num_nodes,
        callbacks=callback_list,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=task_config.eval_freq,
        logger=loggers,
        precision=task_config.precision,
        max_steps=0,
    )

    trainer.validate(
        bif,
        dataloaders=[
            data_module.val_dataloader(),
        ],
    )


if __name__ == "__main__":
    task_config = BaseConfig().parse()
    main(task_config)
