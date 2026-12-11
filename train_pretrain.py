"""Unified entry point for self-supervised pretraining, maintained by member 1.

Member 1 owns the *shared* layer only: argument parsing, seeding, logging and
config resolution. The per-method training loops (AE / DAE / masked AE belong to
member 2, rotation to member 3) plug into ``run_pretrain`` once they land, so no
method-specific code is written here.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

from utils.cli import PRETRAIN_METHODS, make_parser
from utils.dataset import load_config
from utils.logging_utils import build_logger, log_run_header
from utils.seed import read_seed, set_global_seed


def build_parser() -> argparse.ArgumentParser:
    """Build the shared pretraining parser: config path plus run-level overrides."""
    parser = make_parser("Pretrain an encoder with a self-supervised method.")
    parser.add_argument("--method", choices=PRETRAIN_METHODS, required=True)
    parser.add_argument("--seed", type=int, help="Override the seed from the config.")
    parser.add_argument("--epochs", type=int, help="Override pretrain.epochs from the config.")
    parser.add_argument("--batch-size", type=int, help="Override pretrain.batch_size from the config.")
    parser.add_argument("--lr", type=float, help="Override pretrain.learning_rate from the config.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default: auto-detect.")
    parser.add_argument("--split-file", type=Path, help="Override the shared split JSON path.")
    parser.add_argument("--log-dir", type=str, default="results/logs", help="Where run logs are written.")
    return parser


def resolve_run_settings(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    """Merge CLI overrides on top of ``config["pretrain"]`` into one settings dict.

    Every default comes from the config, so a run is reproducible by recording
    only the CLI flags that were actually passed.
    """
    pretrain = config.get("pretrain", {})
    settings: dict[str, Any] = {
        "method": args.method,
        "seed": read_seed(config, args.seed),
        "epochs": args.epochs if args.epochs is not None else pretrain.get("epochs", 10),
        "batch_size": args.batch_size if args.batch_size is not None else pretrain.get("batch_size", 128),
        "lr": args.lr if args.lr is not None else pretrain.get("learning_rate", 1e-3),
        "optimizer": pretrain.get("optimizer", "adam"),
        "noise_std": pretrain.get("noise_std", 0.25),
        "mask": pretrain.get("mask", {}),
        "device": args.device,
        "split_file": args.split_file,
        "embedding_dim": config.get("model", {}).get("embedding_dim", 128),
        "config_path": args.config,
    }
    return settings


def describe_settings(settings: dict[str, Any]) -> None:
    """Log the resolved run settings so the log file alone identifies the run."""
    shown = {k: v for k, v in settings.items() if k != "mask"}
    print("[pretrain] resolved settings:")
    for key, value in shown.items():
        print(f"  {key}: {value}")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, fix the seed, then hand control to the method owner."""
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    settings = resolve_run_settings(args, config)
    seed = set_global_seed(settings["seed"])

    logger = build_logger(
        f"pretrain_{settings['method']}_seed{seed}", log_dir=args.log_dir
    )
    log_run_header(
        logger,
        method=settings["method"],
        seed=seed,
        epochs=settings["epochs"],
        batch_size=settings["batch_size"],
        lr=settings["lr"],
    )
    describe_settings(settings)

    if settings["method"] in ("ae", "dae", "masked_ae", "progressive_masked_ae"):
        from utils.reconstruction_training import run_pretrain
        run_pretrain(config, settings, logger)
        return 0
    parser.exit(1, "This method awaits member 3 implementation.\n")



if __name__ == "__main__":
    main()
