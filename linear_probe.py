"""Entry point reserved for frozen-encoder linear evaluation."""

from pathlib import Path

from utils.cli import LINEAR_PROBE_METHODS, make_parser


def main():
    parser = make_parser("Train a linear classification head on frozen encoder features.")
    parser.add_argument("--method", choices=LINEAR_PROBE_METHODS, required=True)
    parser.add_argument("--label-ratio", type=float, required=True, help="Labeled training fraction.")
    parser.add_argument("--seed", type=int, help="Override the initial experiment seed.")
    parser.add_argument("--encoder-checkpoint", type=Path, help="Path to the pretrained encoder.")
    parser.parse_args()
    parser.exit(1, "Linear evaluation has not been implemented yet.\n")


if __name__ == "__main__":
    main()
