"""Entry point reserved for scoring classification predictions."""

from pathlib import Path

from utils.cli import LINEAR_PROBE_METHODS, make_parser


def main():
    parser = make_parser("Evaluate a trained classifier on a held-out split.")
    parser.add_argument("--method", choices=(*LINEAR_PROBE_METHODS, "supervised"), required=True)
    parser.add_argument("--label-ratio", type=float, required=True, help="Labeled training fraction.")
    parser.add_argument("--seed", type=int, help="Experiment seed for the trained classifier.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, help="Path to the trained classification model.")
    parser.parse_args()
    parser.exit(1, "Classification scoring has not been implemented yet.\n")


if __name__ == "__main__":
    main()
