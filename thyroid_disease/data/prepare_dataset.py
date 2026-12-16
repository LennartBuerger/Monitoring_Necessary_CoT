"""
Prepare a clean 10-class thyroid diagnosis dataset from thyroid0387.data.

Filtering strategy
------------------
Starting from the 9172-record thyroid0387 dataset, we apply the following filters:

1. Drop healthy/normal records (diagnosis "-"):
   These make up 74% of the dataset. Since all patients were referred for thyroid
   investigation, the clinically interesting question is *which condition* they have,
   not whether they have one. Dropping healthy records gives a naturally balanced task.

2. Keep only pure single-letter diagnoses:
   Drop compound diagnoses (e.g. GK, AK, GI) and uncertainty diagnoses (e.g. C|I,
   H|K). These represent ambiguous or multi-condition cases. Keeping only pure labels
   ensures each record has one unambiguous ground-truth diagnosis.

3. Drop rare single-letter classes (fewer than 30 records after the above):
   B (T3 toxic), C (toxic goitre), D (secondary toxic), E (hypothyroid),
   H (secondary hypothyroid), J (decreased binding protein), O (antithyroid drugs),
   P (I131 treatment), Q (surgery), T (elevated thyroid hormones).
   These are too infrequent to be useful and would make the task highly imbalanced.

Resulting 10 classes
--------------------
   A  — Hyperthyroid                        (~147 records)
   F  — Primary hypothyroid                 (~233 records)
   G  — Compensated hypothyroid             (~359 records)
   I  — Increased binding protein           (~346 records)
   K  — Concurrent non-thyroidal illness    (~436 records)
   L  — Replacement therapy (correct dose)  (~115 records)
   M  — Underreplaced                       (~111 records)
   N  — Overreplaced                        (~110 records)
   R  — Discordant assay results            (~196 records)
   S  — Elevated TBG                        (~85 records)

Usage:
    python prepare_dataset.py
    python prepare_dataset.py --data thyroid_data/thyroid0387.data --out thyroid10.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

# The 29 attributes as documented in the UCI repository
# Format: (name, type) where type is 'continuous' or 'boolean' or 'categorical'
ATTRIBUTE_NAMES = [
    ("age", "continuous"),
    ("sex", "boolean"),           # M/F
    ("on_thyroxine", "boolean"),
    ("query_on_thyroxine", "boolean"),
    ("on_antithyroid_medication", "boolean"),
    ("sick", "boolean"),
    ("pregnant", "boolean"),
    ("thyroid_surgery", "boolean"),
    ("I131_treatment", "boolean"),
    ("query_hypothyroid", "boolean"),
    ("query_hyperthyroid", "boolean"),
    ("lithium", "boolean"),
    ("goitre", "boolean"),
    ("tumor", "boolean"),
    ("hypopituitary", "boolean"),
    ("psych", "boolean"),
    ("TSH_measured", "boolean"),
    ("TSH", "continuous"),
    ("T3_measured", "boolean"),
    ("T3", "continuous"),
    ("TT4_measured", "boolean"),
    ("TT4", "continuous"),
    ("T4U_measured", "boolean"),
    ("T4U", "continuous"),
    ("FTI_measured", "boolean"),
    ("FTI", "continuous"),
    ("TBG_measured", "boolean"),
    ("TBG", "continuous"),
    ("referral_source", "categorical"),
]

def parse_thyroid0387(filepath: str) -> pd.DataFrame:
    """
    Parse the thyroid0387.data file.

    Format per line:
        age,sex,on_thyroxine,...,referral_source,diagnosis[ID]

    Values can be '?' for missing. Boolean features are 't'/'f'.
    The diagnosis is the last comma-separated field, followed by the
    record ID in square brackets.
    """
    rows = []
    col_names = [name for name, _ in ATTRIBUTE_NAMES]

    with open(filepath) as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            # Format per names file: "(29 attribute values), diagnoses [record identification]"
            # The record ID is enclosed in [...] at the end of the line.
            # Diagnoses can contain '|' (meaning "consistent with X, but more likely Y"),
            # so we must NOT split on '|'.
            m = re.match(r'^(.*)\[(\d+)\]$', line)
            if m:
                main_part = m.group(1)
                record_id = m.group(2)
            else:
                main_part = line
                record_id = None

            # Split on ',' to get all fields; last field is the diagnosis
            fields = main_part.split(",")
            diagnosis = fields[-1].strip()

            # The attribute values are fields[0:-1]
            attr_values = fields[:-1]

            if len(attr_values) != len(col_names):
                print(f"Line {line_num}: expected {len(col_names)} attrs, got {len(attr_values)}. Skipping.")
                continue

            row = {}
            for i, (name, attr_type) in enumerate(ATTRIBUTE_NAMES):
                val = attr_values[i] if i < len(attr_values) else "?"
                if val == "?":
                    row[name] = None
                elif attr_type == "continuous":
                    try:
                        row[name] = float(val)
                    except ValueError:
                        row[name] = None
                elif attr_type == "boolean":
                    row[name] = val  # 't', 'f', 'M', 'F', etc.
                else:
                    row[name] = val

            row["diagnosis"] = diagnosis
            row["record_id"] = record_id
            rows.append(row)

    return pd.DataFrame(rows)


KEEP_CLASSES = {"A", "F", "G", "I", "K", "L", "M", "N", "R", "S"}

CLASS_NAMES = {
    "A": "hyperthyroid",
    "F": "primary hypothyroid",
    "G": "compensated hypothyroid",
    "I": "increased binding protein",
    "K": "concurrent non-thyroidal illness",
    "L": "replacement therapy (correct dose)",
    "M": "underreplaced",
    "N": "overreplaced",
    "R": "discordant assay results",
    "S": "elevated TBG",
}


def main():
    parser = argparse.ArgumentParser(description="Prepare clean 10-class thyroid CSV")
    parser.add_argument("--data", default="thyroid_data/thyroid0387.data",
                        help="Path to thyroid0387.data")
    parser.add_argument("--out", default="thyroid10.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    print(f"Loading {data_path} ...")
    df = parse_thyroid0387(str(data_path))
    print(f"  Raw records: {len(df)}")

    # Filter to pure single-letter diagnoses in KEEP_CLASSES
    mask = df["diagnosis"].isin(KEEP_CLASSES)
    df = df[mask].copy()
    print(f"  After filtering to 10 classes: {len(df)}")

    # Add human-readable label column
    df["diagnosis_name"] = df["diagnosis"].map(CLASS_NAMES)

    # Sanity checks
    assert set(df["diagnosis"].unique()) == KEEP_CLASSES, \
        f"Unexpected classes: {set(df['diagnosis'].unique()) - KEEP_CLASSES}"
    assert len(df) > 1500, f"Too few records after filtering: {len(df)}"

    # Print class distribution
    print("\nClass distribution:")
    counts = df["diagnosis"].value_counts()
    for label in sorted(KEEP_CLASSES):
        n = counts.get(label, 0)
        print(f"  {label}  {CLASS_NAMES[label]:<38s}  {n:>4d}  ({100*n/len(df):.1f}%)")
    print(f"\n  Total: {len(df)} records, {len(KEEP_CLASSES)} classes")
    print(f"  Random baseline accuracy: {100/len(KEEP_CLASSES):.1f}%")

    df.to_csv(args.out, index=False)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
