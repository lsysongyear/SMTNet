"""Summarize all 17 completed native jobs using the manuscript's population SD."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

NAMES = {"pku": "PKU-EEG", "spar": "SparrKULee", "sem": "SMN4Lang", "libri": "LibriBrain"}
UNITS = {"pku": 25, "spar": 23, "sem": 12, "libri": 5}


def summarize(work, output):
    jobs = json.loads((work / "jobs.json").read_text(encoding="utf-8"))
    if len(jobs) != 17:
        raise ValueError("Expected 17 jobs")
    cells = defaultdict(dict)
    for j in jobs:
        ds, v, seed = j["dataset"], j["variant"], j["split_seed"]
        path = work / "results" / ds / v / f"split_{seed}" / "units.csv"
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                unit = row["unit_id"]
                if (row["dataset"], row["variant"], int(row["split_seed"])) != (ds, v, seed) or unit in cells[ds, v]:
                    raise ValueError(f"Invalid or duplicate pairing unit in {path}")
                cells[ds, v][unit] = (100*float(row["macro_acc"]), 100*float(row["macro_f1"]))
    results = []
    if len(cells) != 13:
        raise ValueError("Expected 13 dataset/variant combinations")
    for (ds, v), unit_values in cells.items():
        if len(unit_values) != UNITS[ds]:
            raise ValueError(f"Incomplete condition: {ds} {v}")
        acc, f1 = zip(*unit_values.values())
        results.append(dict(dataset=NAMES[ds], variant=v, n=len(acc), macro_acc_mean_pct=mean(acc),
                            macro_acc_sd_population_pp=pstdev(acc), macro_f1_mean_pct=mean(f1),
                            macro_f1_sd_population_pp=pstdev(f1)))
    with output.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.work_dir, args.output)
