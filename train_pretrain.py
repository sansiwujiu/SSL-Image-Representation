"""Entry point reserved for self-supervised pretraining."""

from utils.cli import PRETRAIN_METHODS, make_parser


def main():
    parser = make_parser("Pretrain an encoder with a self-supervised method.")
    parser.add_argument("--method", choices=PRETRAIN_METHODS, required=True)
    parser.add_argument("--seed", type=int, help="Override the initial experiment seed.")
    parser.parse_args()
    parser.exit(1, "Self-supervised pretraining has not been implemented yet.\n")


if __name__ == "__main__":
    main()
