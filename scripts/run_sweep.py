"""Reserved command interface for experiment execution."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Sweep configuration path")
    parser.parse_args()
    parser.exit(2, "Experiment execution is not implemented yet.\n")


if __name__ == "__main__":
    main()
