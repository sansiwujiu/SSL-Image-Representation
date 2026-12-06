"""Entry point reserved for Fashion-MNIST data preparation."""

from utils.cli import make_parser


def main():
    parser = make_parser("Prepare data and shared Fashion-MNIST splits.")
    parser.parse_args()
    parser.exit(1, "Data preparation has not been implemented yet.\n")


if __name__ == "__main__":
    main()
