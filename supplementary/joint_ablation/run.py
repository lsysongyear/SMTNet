"""Execute one prepared native training/evaluation task and export its unit scores."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

N_UNITS = {"pku": 25, "spar": 23, "sem": 12, "libri": 1}


def collect(job, dest):
    dataset = job["dataset"]
    files = sorted((dest / "native").rglob("test_results.npz"))
    if dataset != "libri":
        files = [p for p in files if p.parent.name == "pretrain_eval"]
    if len(files) != N_UNITS[dataset]:
        raise ValueError(f"Expected {N_UNITS[dataset]} evaluation files, found {len(files)}")
    rows = []
    for path in files:
        log = json.loads((path.parent / "test_log.json").read_text(encoding="utf-8"))
        unit = str(job["split_seed"]) if dataset == "libri" else str(log["subject"])
        with np.load(path, allow_pickle=False) as data:
            y, pred = (np.ravel(data[k]) for k in ("targets", "preds"))
            if y.shape != pred.shape or not (np.isin(y, [0, 1]).all() and np.isin(pred, [0, 1]).all()):
                raise ValueError(f"Invalid binary targets or predictions: {path}")
            tn, fp, fn, tp = map(int, np.bincount(2*y.astype(np.int64)+pred.astype(np.int64), minlength=4))
        if not ((tp+fn) and (tn+fp)):
            raise ValueError(f"Macro_Acc requires both test classes: {path}")
        acc = (tp/(tp+fn) + tn/(tn+fp))/2
        macro_f1 = (2*tp/(2*tp+fp+fn) + 2*tn/(2*tn+fp+fn))/2
        if dataset == "libri":
            metrics, = (v for k, v in log.items() if k.startswith("top1:"))
            prefix = "test_"
        else:
            metrics, prefix = log, ""
        if not (abs(metrics[prefix+"macro_acc"]-acc) < 1e-5 and abs(metrics[prefix+"macro_f1"]-macro_f1) < 1e-5):
            raise ValueError(f"Confusion counts and native test metrics disagree: {path}")
        rows.append({"dataset": dataset, "variant": job["variant"], "split_seed": job["split_seed"],
                     "unit_id": unit, "macro_acc": acc, "macro_f1": macro_f1})
    if len({r["unit_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate evaluation units")
    tmp = dest / "units.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest / "units.csv")


def run(work, index, preflight):
    jobs = json.loads((work / "jobs.json").read_text(encoding="utf-8"))
    if not 0 <= index < len(jobs):
        raise ValueError(f"Task index must be in [0, {len(jobs)-1}]")
    job = jobs[index]
    dest = work / "results" / job["dataset"] / job["variant"] / f"split_{job['split_seed']}"
    env = dict(os.environ, SMTNET_PROTOCOL_SHA256=job["protocol_sha256"], SMTNET_PREFLIGHT="0")
    config_path = dest / "input.yaml"
    if preflight:
        env["SMTNET_PREFLIGHT"] = "1"
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        cfg["general"]["output_path"] = str(dest / "preflight")
        config_path = dest / "preflight.yaml"
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    elif (dest / "native").exists():
        raise FileExistsError(f"Existing native output; use a new work directory: {dest}")
    command = [sys.executable, job["train"], "--config", str(config_path), "--search-space",
               str(dest / "search.yaml"), "--run-index", "0", *job["args"]]
    subprocess.run(command, cwd=work / "src" / job["project"], env=env, check=True)
    if not preflight:
        collect(job, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run(args.work_dir.resolve(), args.index, args.preflight)
