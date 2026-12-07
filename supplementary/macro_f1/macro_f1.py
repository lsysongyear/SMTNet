"""Recover binary Macro-F1 from selected test outputs and aggregate per unit."""

import argparse
import csv
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path


SIZES = {"PKU-EEG": 25, "SparrKULee": 23, "SMN4Lang": 12, "LibriBrain": 5}
KEY = ("dataset", "experiment", "condition")
UNIT = (*KEY, "unit", "macro_f1")
SUMMARY = (*KEY, "n", "macro_f1_mean_pct", "macro_f1_population_sd_pp")


def read_csv(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing columns {set(fields) - set(reader.fieldnames or [])}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: empty table")
    return rows


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def from_counts(tn, fp, fn, tp):
    def term(correct):
        denom = 2 * correct + fp + fn
        return 2 * correct / denom if denom else 0.0
    return (term(tn) + term(tp)) / 2


def native_score(path):
    if path.name == "test_results.npz":
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            y, p = data["targets"].ravel(), data["preds"].ravel()
            if not len(y) or y.shape != p.shape or not (
                np.isin(y, [0, 1]).all() and np.isin(p, [0, 1]).all()
            ):
                raise ValueError(f"{path}: expected aligned, binary targets and predictions")
            counts = np.bincount(2 * y.astype(np.int64) + p.astype(np.int64), minlength=4)
        return from_counts(*map(int, counts))
    if path.name not in {"test_metrics.json", "test_log.json"}:
        raise ValueError(f"{path}: expected a native test log or test_results.npz")
    obj = json.loads(path.read_text(encoding="utf-8"))
    keys = [k for k in obj if k.startswith("top1:")]
    if keys:
        if len(keys) != 1:
            raise ValueError(f"{path}: ambiguous selected-checkpoint record")
        obj = {k[5:]: v for k, v in obj[keys[0]].items() if k.startswith("test_")}
    values = []
    for i in (0, 1):
        precision, recall = (float(obj[f"class{i}_{m}"]) for m in ("precision", "recall"))
        if not (0 <= precision <= 1 and 0 <= recall <= 1):
            raise ValueError(f"{path}: invalid precision/recall")
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    score = float(obj["macro_f1"])
    if not 0 <= score <= 1 or not math.isclose(score, sum(values) / 2, abs_tol=1e-6):
        raise ValueError(f"{path}: native Macro-F1 inconsistent with precision/recall")
    return score


def group_units(rows):
    groups = defaultdict(dict)
    for row in rows:
        group = tuple(row[k] for k in KEY)
        dataset = group[0]
        if dataset not in SIZES or not all(group):
            raise ValueError(f"Unknown dataset or missing experiment/condition: {group}")
        unit, value = row["unit"], float(row["macro_f1"])
        prefix = "split_" if dataset == "LibriBrain" else "sub-"
        if not unit.startswith(prefix) or not unit[len(prefix):].isdigit():
            raise ValueError(f"{group}: invalid unit {unit}")
        unit_id = int(unit[len(prefix):])
        if unit_id in groups[group] or not 0 <= value <= 1:
            raise ValueError(f"{group}: duplicate unit {unit} or invalid Macro-F1 {value}")
        groups[group][unit_id] = value
    return groups


def summarize(rows):
    output = []
    for group, units in group_units(rows).items():
        dataset = group[0]
        if len(units) != SIZES[dataset] or (dataset == "LibriBrain" and set(units) != set(range(42, 47))):
            raise ValueError(f"{group}: unexpected evaluation units: {sorted(units)}")
        percent = [value * 100 for value in units.values()]
        output.append(dict(zip(SUMMARY, (*group, len(units), statistics.mean(percent), statistics.pstdev(percent)))))
    return output


def discover(run_table, output):
    rows = []
    for r in read_csv(run_table, (*KEY, "run_dir", "split_seed")):
        dataset, experiment = r["dataset"], r["experiment"]
        root = run_table.parent / r["run_dir"]
        if dataset not in SIZES or not root.is_dir():
            raise ValueError(f"Unknown dataset or missing selected run: {root}")
        if dataset == "LibriBrain":
            seed = int(r["split_seed"])
            if seed not in range(42, 47):
                raise ValueError(f"Unknown LibriBrain split: {seed}")
            suffix = "test_results.npz" if experiment == "joint_ablation" else "test_log.json"
            files = [(f"split_{seed}", root / suffix)]
        elif experiment == "scaling":
            files = [(p.parent.name, p) for p in sorted(root.glob("per_subject/sub-*/test_metrics.json"))]
        else:
            suffix = "test_results.npz" if experiment == "joint_ablation" else "test_log.json"
            files = [(p.parent.parent.name, p) for p in sorted(root.glob(f"sub-*/pretrain_eval/{suffix}"))]
        if len(files) != (1 if dataset == "LibriBrain" else SIZES[dataset]):
            raise ValueError(f"{root}: unexpected test artifact count ({len(files)})")
        for unit, path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append({**{k: r[k] for k in KEY}, "unit": unit,
                         "file": os.path.relpath(path.resolve(), output.parent.resolve())})
    write_csv(output, rows, (*KEY, "unit", "file"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, note in (("discover", "build an artifact manifest from selected run directories"),
                       ("extract", "extract one score per native test artifact"),
                       ("summarize", "aggregate complete evaluation groups")):
        command = commands.add_parser(name, help=note)
        command.add_argument("input", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    if args.command == "discover":
        discover(args.input, args.output)
    elif args.command == "summarize":
        write_csv(args.output, summarize(read_csv(args.input, UNIT)), SUMMARY)
    else:
        manifest = read_csv(args.input, (*KEY, "unit", "file"))
        rows = [{**{k: r[k] for k in (*KEY, "unit")},
                 "macro_f1": native_score(args.input.parent / r["file"])} for r in manifest]
        group_units(rows)
        write_csv(args.output, rows, UNIT)


if __name__ == "__main__":
    main()
