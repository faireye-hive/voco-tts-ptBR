#!/usr/bin/env python3
"""Make a leakage-safe M1/train-validation split from one batch-1 Parquet."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def text_hash(text):
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("../DATASET/batch1/train-m1.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/batch1-m1-split"))
    parser.add_argument("--all-batches", action="store_true", help="Use every row for the selected voice, including rows with null batch")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", default="tiny-broca-batch1-m1-v1")
    parser.add_argument("--force", action="store_true", help="Replace only the two generated split files")
    args = parser.parse_args()

    if not 0.01 <= args.validation_fraction <= 0.5:
        parser.error("--validation-fraction must be between 0.01 and 0.5")
    if not args.input.is_file():
        raise SystemExit(f"Input Parquet not found: {args.input}")

    outputs = [args.output / "train.parquet", args.output / "validation.parquet"]
    existing = [path for path in outputs if path.exists()]
    if existing and not args.force:
        raise SystemExit(f"Split files already exist ({', '.join(str(p) for p in existing)}); use --force to replace them")

    table = pq.read_table(args.input)
    required = {"id", "text", "voice", "audio", "batch"}
    missing = sorted(required - set(table.column_names))
    if missing:
        raise SystemExit(f"Parquet is missing required columns: {', '.join(missing)}")

    voice_filter = pc.equal(table["voice"], "M1")
    selection_filter = voice_filter if args.all_batches else pc.and_(pc.equal(table["batch"], 1), voice_filter)
    selected = table.filter(selection_filter)
    if selected.num_rows == 0:
        raise SystemExit("No rows matched batch=1 and voice=M1; the input was not split.")

    text_values = selected["text"].to_pylist()
    invalid_text_rows = [i for i, value in enumerate(text_values) if not isinstance(value, str) or not value.strip()]
    if invalid_text_rows:
        keep = [i for i, value in enumerate(text_values) if isinstance(value, str) and value.strip()]
        selected = selected.take(pa.array(keep, type=pa.int64()))
        text_values = [text_values[i] for i in keep]

    groups = defaultdict(list)
    for index, text in enumerate(text_values):
        groups[text_hash(text)].append(index)

    train_indices, validation_indices = [], []
    for key, indices in groups.items():
        digest = hashlib.sha256(f"{args.seed}:{key}".encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], "big") / 2**64
        target = validation_indices if value < args.validation_fraction else train_indices
        target.extend(indices)

    if not validation_indices:
        key = sorted(groups)[-1]
        move = set(groups[key])
        train_indices = [index for index in train_indices if index not in move]
        validation_indices.extend(groups[key])
    if not train_indices:
        raise SystemExit("Not enough distinct text groups to create both train and validation files.")

    args.output.mkdir(parents=True, exist_ok=True)
    for name, indices in (("train", train_indices), ("validation", validation_indices)):
        split = selected.take(pa.array(sorted(indices), type=pa.int64()))
        split_column = split.schema.get_field_index("split")
        split_values = pa.array([name] * split.num_rows, type=pa.string())
        if split_column < 0:
            split = split.append_column("split", split_values)
        else:
            split = split.set_column(split_column, "split", split_values)
        pq.write_table(split, args.output / f"{name}.parquet", compression="zstd", row_group_size=64)

    summary = {
        "source": str(args.input.resolve()),
        "batch": "all" if args.all_batches else 1,
        "voice": "M1",
        "seed": args.seed,
        "requested_validation_fraction": args.validation_fraction,
        "invalid_text_rows_dropped": len(invalid_text_rows),
        "train_rows": len(train_indices),
        "validation_rows": len(validation_indices),
        "distinct_texts": len(groups),
        "train_file": str((args.output / "train.parquet").resolve()),
        "validation_file": str((args.output / "validation.parquet").resolve()),
    }
    (args.output / "split-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
