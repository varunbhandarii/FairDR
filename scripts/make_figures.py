"""Reserved command interface for reproducible figures."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="Directory containing experiment manifests")
    parser.parse_args()
    parser.exit(2, "Figure generation is not implemented yet.\n")


if __name__ == "__main__":
    main()
