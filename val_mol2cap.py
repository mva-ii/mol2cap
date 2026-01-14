import os
from argparse import ArgumentParser, Namespace

import lightning as pl
import torch
import yaml
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger
from transformers import AutoTokenizer  # type: ignore

import app_config
from mol2cap.data.molecule_datamodule import MoleculeDatamodule
from mol2cap.t5_multimodal_model import T5MultimodalModel
from mol2cap.utils import print_model_params, set_nested_attr
from kagglehub.config import get_kaggle_credentials  # type: ignore
import kagglehub  # type: ignore
import wandb


def main(args):
    if not get_kaggle_credentials():
        kagglehub.login()
    try:
        kagglehub.whoami()
    except Exception:
        print("Kaggle login failed. Please check your credentials.")

    wandb.login()

    seed_everything(42)

    # # Check service logins before starting training
    # check_service_logins()

    device = torch.device("cuda" if args.cuda else "cpu")
    print(f"Device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.t5.pretrained_model_name_or_path)
    tokenizer.add_tokens(["α", "β", "γ", "<boc>", "<eoc>"])

    data_module = MoleculeDatamodule(
        roberta_pretrained_model_name_or_path=args.roberta.pretrained_model_name_or_path,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    data_module.prepare_data()
    data_module.setup()

    args.tokenizer = Namespace()
    args.tokenizer.pad_token_id = tokenizer.pad_token_id
    args.train_size = len(data_module.train_dataset)
    checkpoint_path = app_config.CKPT_PATH
    model = T5MultimodalModel(args)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    model.eval()
    model.tokenizer = tokenizer
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device)["state_dict"],
        strict=False,
    )

    print_model_params(model)

    on_best_eval_loss_callback = ModelCheckpoint(
        dirpath=args.output_folder,
        filename="ckpt_{epoch}_{eval_loss}",
        save_top_k=20,
        verbose=True,
        monitor="eval_loss",
        mode="min",
    )
    early_stopping = EarlyStopping(
        monitor="eval_loss",
        patience=5,
        mode="min",
        verbose=True,
    )

    wandb_logger = WandbLogger(
        log_model="all",
        project="mol2text-retrieval",
        name=os.path.splitext(os.path.basename(args.model_config))[0],
        entity="mva-altegrad-challenge",
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    trainer = pl.Trainer(
        callbacks=[on_best_eval_loss_callback, early_stopping, lr_monitor],
        max_epochs=args.epochs,
        accelerator="cuda" if args.cuda else "cpu",
        strategy="ddp_find_unused_parameters_true" if args.num_devices > 1 else "auto",
        devices=args.num_devices,
        precision=args.precision,  # 32 if has more vram
        gradient_clip_val=10.0,
        limit_val_batches=20,
        logger=[wandb_logger],
        accumulate_grad_batches=args.grad_accum,
        deterministic=True,
    )

    trainer.validate(model, data_module)


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--num_devices", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.04)
    parser.add_argument("--precision", type=str, default="32")
    parser.add_argument(
        "--model_config", type=str, default="src/mol2cap/configs/config_train.yaml"
    )
    parser.add_argument("--output_folder", type=str, default="weights/")

    args = parser.parse_args()
    model_config = yaml.safe_load(open(args.model_config, "r"))
    for key, value in model_config.items():
        set_nested_attr(args, key, value)

    main(args)
