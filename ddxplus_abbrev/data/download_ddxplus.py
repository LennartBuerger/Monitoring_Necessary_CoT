"""Download the DDXPlus dataset files we need from Hugging Face.

Pulls only the files that prepare_dataset.py uses:
  - test.csv              (89 MB — patients we evaluate on)
  - release_evidences.json
  - release_conditions.json

train.csv (671 MB) and validate.csv are not needed and are skipped.

Files are saved to ddxplus_abbrev/data/ddxplus_data/.
"""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "aai530-group6/ddxplus"
FILES = ["test.csv", "release_evidences.json", "release_conditions.json"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=str,
        default=str(Path(__file__).parent / "ddxplus_data"),
        help="Directory to save the downloaded files.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(FILES)} files from {REPO_ID} to {out_dir} ...")

    for fname in FILES:
        print(f"  • {fname} ...", flush=True)
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=fname,
            repo_type="dataset",
            local_dir=str(out_dir),
        )
        size_mb = Path(local_path).stat().st_size / 1e6
        print(f"    -> {local_path}  ({size_mb:.1f} MB)")

    print("\nDone.")


if __name__ == "__main__":
    main()
