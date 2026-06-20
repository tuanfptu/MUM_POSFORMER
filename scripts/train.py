import argparse
import sys
from pathlib import Path
import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger

# Add third_party/PosFormer and src to path for imports
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "third_party" / "PosFormer"))
sys.path.insert(0, str(repo_root))

from Pos_Former.datamodule import CROHMEDatamodule
from src.lit_mum_posformer import LitMumPosFormer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs to use")
    parser.add_argument("--dry-run", action="store_true", help="Run a quick dry-run (1 epoch, tiny data limit)")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    
    # Set random seed
    seed = config["experiment"].get("seed", 42)
    pl.seed_everything(seed)

    # 1. Initialize Datamodule
    data_root = Path(config["data"]["root"])
    eval_splits = config["data"]["eval_splits"]
    # We validate on the first split in the configuration (usually 2014)
    validation_split = eval_splits[0]

    datamodule = CROHMEDatamodule(
        zipfile_path=str(data_root),
        test_year=validation_split,
        train_batch_size=config["train"]["batch_size"],
        eval_batch_size=config["train"].get("eval_batch_size", 4),
        num_workers=4,
    )

    # 2. Initialize Model
    model_cfg = config.get("model", {})
    model = LitMumPosFormer(
        # Model hyperparameters (read from config, fallback to PosFormer baseline defaults)
        d_model=model_cfg.get("d_model", 256),
        growth_rate=model_cfg.get("growth_rate", 24),
        num_layers=model_cfg.get("num_layers", 16),
        nhead=model_cfg.get("nhead", 8),
        num_decoder_layers=model_cfg.get("num_decoder_layers", 3),
        dim_feedforward=model_cfg.get("dim_feedforward", 1024),
        dropout=model_cfg.get("dropout", 0.3),
        dc=model_cfg.get("dc", 32),
        cross_coverage=model_cfg.get("cross_coverage", True),
        self_coverage=model_cfg.get("self_coverage", True),
        beam_size=model_cfg.get("beam_size", 10),
        max_len=model_cfg.get("max_len", 200),
        alpha=model_cfg.get("alpha", 1.0),
        early_stopping=model_cfg.get("early_stopping", False),
        temperature=model_cfg.get("temperature", 1.0),
        # Training parameters from config
        learning_rate=config["train"].get("learning_rate", 0.0001),
        patience=20,
        init_checkpoint=model_cfg.get("init_checkpoint"),
        mask_ratio=config["train"].get("mask_ratio", 0.15),
        lambda_latex=config["train"].get("lambda_latex", 1.0),
        lambda_mask=config["train"].get("lambda_mask", 0.0),
        lambda_count=config["train"].get("lambda_count", 0.0),
        lambda_tree=config["train"].get("lambda_tree", 0.0),
        error_weighting=config["train"].get("error_weighting"),
    )

    # 3. Setup Callbacks
    output_dir = Path(config["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        monitor="val_ExpRate",
        mode="max",
        save_top_k=1,
        save_last=True,
        filename="{epoch}-{step}-{val_ExpRate:.4f}",
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    callbacks = [checkpoint_callback, lr_monitor]

    # 4. Setup Logger
    logger = None
    if config.get("wandb") and config["wandb"].get("enabled"):
        print(f"Initializing WandB Logger: {config['wandb']['run_name']}")
        logger = WandbLogger(
            project=config["wandb"]["project"],
            entity=config["wandb"].get("entity"),
            name=config["wandb"]["run_name"],
            save_dir=str(output_dir),
        )
    else:
        print("Using default TensorBoard Logger")
        logger = TensorBoardLogger(save_dir=str(output_dir), name="tb_logs")

    # 5. Initialize Trainer
    max_epochs = 1 if args.dry_run else config["train"]["epochs"]
    limit_train_batches = 5 if args.dry_run else 1.0
    limit_val_batches = 5 if args.dry_run else 1.0

    trainer = pl.Trainer(
        default_root_dir=str(output_dir),
        max_epochs=max_epochs,
        gpus=args.gpus if torch.cuda.is_available() else 0,
        callbacks=callbacks,
        logger=logger,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        num_sanity_val_steps=1 if args.dry_run else 2,
    )

    # 6. Fit Model
    print("Starting training...")
    trainer.fit(model, datamodule=datamodule)
    print("Training finished!")


if __name__ == "__main__":
    main()
