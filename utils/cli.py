"""Shared arguments for the command-line entry points."""

import argparse
from pathlib import Path

PRETRAIN_METHODS = ("ae", "dae", "masked_ae", "rotation", "progressive_masked_ae")
LINEAR_PROBE_METHODS = ("random", *PRETRAIN_METHODS)
DEFAULT_CONFIG = Path("configs/default.json")


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Experiment configuration (default: %(default)s).",
    )
    return parser
