"""Download the TREC question classification files into data/raw/.

Source: Li & Roth (2002), Cognitive Computation Group, University of Pennsylvania.
    https://cogcomp.seas.upenn.edu/Data/QA/QC/

Usage (from the repository root):
    python src/download_data.py

The raw files are also committed in data/raw/, so this script is only needed
to re-create them from the original source.
"""
from pathlib import Path
from urllib.request import urlopen

BASE_URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC/"
FILES = {
    "train_5500.label": 5452,  # file name -> expected number of questions
    "TREC_10.label": 500,
}
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def download(name: str, expected_lines: int) -> None:
    """Download one file to data/raw/ and check that it has the expected number of lines."""
    target = RAW_DIR / name
    with urlopen(BASE_URL + name, timeout=60) as response:
        content = response.read()
    target.write_bytes(content)
    n_lines = len([line for line in content.splitlines() if line.strip()])
    status = "OK" if n_lines == expected_lines else f"WARNING: expected {expected_lines}"
    print(f"{name}: {n_lines} questions ({status})")


def main() -> None:
    """Download all TREC files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        download(name, expected)


if __name__ == "__main__":
    main()
