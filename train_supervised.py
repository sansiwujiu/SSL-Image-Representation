"""Entry point reserved for the end-to-end supervised baseline."""

from utils.cli import make_parser


def main():
    parser = make_parser("Train the supervised CNN baseline end to end.")
    parser.add_argument("--label-ratio", type=float, required=True, help="Labeled training fraction.")
    parser.add_argument("--seed", type=int, help="Override the initial experiment seed.")
    parser.parse_args()
    parser.exit(1, "Supervised training has not been implemented yet.\n")


if __name__ == "__main__":
    main()
