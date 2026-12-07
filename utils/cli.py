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


def make_evaluation_parser(description, methods):
    parser = make_parser(description)
    parser.add_argument("--method", choices=methods, required=True)
    parser.add_argument("--label-ratio", type=float, required=True, help="Labeled training fraction.")
    parser.add_argument("--seed", type=int, help="Override the initial experiment seed.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split-file", type=Path, help="Override the shared training split JSON path.")
    return parser
