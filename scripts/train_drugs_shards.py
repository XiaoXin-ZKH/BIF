import os
import sys
import shlex
import subprocess
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
print("[INFO] Working directory:", os.getcwd())

import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.progress.tqdm_progress import TQDMProgressBar
from pytorch_lightning import seed_everything

from configs.base_config import BaseConfig
from utils.utils import instantiate_from_config
from utils.modelrunner import modelrunner

from drugs_shard_pipeline.datamodule import build_drugs_shard_datamodule


torch.set_float32_matmul_precision("medium")


def cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def build_tensorboard(summary_name: str):
    tbp = os.environ.get("TENSORBOARD_PORT")
    if tbp is None:
        print("[INFO] TENSORBOARD_PORT is not set. Skip auto-launching TensorBoard.")
        return

    command = f"tensorboard --logdir {summary_name} --port {tbp} --bind_all"
    print("tensorboard dir", summary_name)
    subprocess.Popen(
        shlex.split(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=os.environ.copy(),
    )


def build_trainer(task_config, callbacks, loggers, plugins):
    devices = int(os.environ.get("DRUGS_DEVICES", "1"))
    strategy = os.environ.get("DRUGS_STRATEGY", "ddp_find_unused_parameters_true")
    accelerator = os.environ.get("DRUGS_ACCELERATOR", "gpu")

    accumulate_grad_batches = int(
        os.environ.get(
            "DRUGS_ACCUMULATE_GRAD_BATCHES",
            cfg_get(task_config, "accumulate_grad_batches", 4),
        )
    )

    print("=" * 80)
    print("[Trainer]")
    print(f"accelerator:              {accelerator}")
    print(f"devices:                  {devices}")
    print(f"strategy:                 {strategy}")
    print(f"accumulate_grad_batches:  {accumulate_grad_batches}")
    print(f"precision:                {task_config.precision}")
    print(f"max_steps:                {task_config.max_steps}")
    print("=" * 80)

    return pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        accumulate_grad_batches=accumulate_grad_batches,
        num_nodes=1,
        callbacks=callbacks,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=None,
        val_check_interval=task_config.eval_freq,
        logger=loggers,
        plugins=plugins,
        precision=task_config.precision,
        max_steps=task_config.max_steps,
    )


def main(task_config):
    print("=" * 80)
    print("[DEBUG] task_config.data_config")
    print(task_config.data_config)
    print("[DEBUG] data_config.shard_root:", getattr(task_config.data_config, "shard_root", None))
    print("=" * 80)

    data_module = build_drugs_shard_datamodule(task_config.data_config)

    if task_config.resume_from_path != "none":
        load_ckpt_path = task_config.resume_from_path
        bif, task_config = modelrunner(load_ckpt_path)

        if not os.path.exists(os.path.join("artifacts", "viz")):
            os.makedirs(os.path.join("artifacts", "viz"))

        bif.viz_dir = os.path.join("artifacts", "viz")

    else:
        task_config.model_config.params["data_type"] = task_config.data_config.data_type

        task_config.model_config.params.architecture_config.params.signal_num_channels = (
            task_config.model_config.params.input_signal_num_channels
        )
        task_config.model_config.params.architecture_config.params.proj_dim = (
            task_config.model_config.params.architecture_config.params.pos_embed_config.params.output_num_channels
        )
        task_config.model_config.params.architecture_config.params.coord_num_channels = (
            task_config.model_config.params.input_coord_num_channels
        )
        task_config.model_config.params["viz_dir"] = os.path.join("artifacts", "viz")
        task_config.model_config.params.train_config.max_steps = task_config.max_steps

        bif = instantiate_from_config(task_config.model_config)
        load_ckpt_path = None
        bif.opt = task_config

    callbacks = []

    checkpoint_callback = ModelCheckpoint(
        monitor="loss/mse_epoch",
        save_last=True,
        dirpath="artifacts",
        filename="model-best-iter{step:08d}-mse_loss{loss/mse_epoch:.5f}",
        auto_insert_metric_name=False,
        save_top_k=3,
        mode="min",

        # every_n_train_steps=task_config.eval_freq,

        every_n_epochs=1,
        save_on_train_epoch_end=True,
    )

    bar = TQDMProgressBar(refresh_rate=1)
    callbacks.extend([checkpoint_callback, bar])

    tb_logger = TensorBoardLogger("logs/")
    build_tensorboard("./logs/")
    loggers = [tb_logger]

    seed_everything(42, workers=True)

    trainer = build_trainer(
        task_config=task_config,
        callbacks=callbacks,
        loggers=loggers,
        plugins=[],
    )

    trainer.fit(
        bif,
        train_dataloaders=data_module.train_dataloader(),
        val_dataloaders=[data_module.val_dataloader()],
        ckpt_path=load_ckpt_path,
    )

    trainer.validate(
        bif,
        dataloaders=[data_module.val_dataloader()],
    )


if __name__ == "__main__":
    task_config = BaseConfig().parse()
    torch.cuda.empty_cache()
    main(task_config)
