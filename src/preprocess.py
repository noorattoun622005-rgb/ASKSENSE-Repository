"""Clean the raw TREC files and create the fixed train / validation / test split.

Planned steps: remove duplicates and train-test overlaps, repair the encoding error,
normalise Penn-Treebank quotes, lowercase, keep stop words; split off a stratified
10% validation set (seed 42); write the results to data/processed/.

We will write this in the next phase.
"""

SEED = 42


def main() -> None:
    """Runs this step."""
    raise NotImplementedError("Coming soon")


if __name__ == "__main__":
    main()
