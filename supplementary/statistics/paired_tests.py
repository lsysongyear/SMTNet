"""Calculate paired one-sided t tests on the released unit-level test Macro_Acc."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import t as student_t


HERE = Path(__file__).resolve().parent
UNIT_COUNTS = {"PKU-EEG": 25, "SparrKULee": 23, "SMN4Lang": 12, "LibriBrain": 5}
FULL = "brain_magic_speech_v7"
SINGLE = ("brain_magic_no_subject_attn", "brain_magic_no_short_conv", "brain_magic_no_feature_encoder")
JOINT = ("no_spatial_multiscale", "no_spatial_brainmagick", "no_multiscale_brainmagick",
         "no_spatial_multiscale_brainmagick")
SCALES = (5, 10, 20, 50, 80, 100)


def variants(dataset):
    if dataset == "LibriBrain":
        return SINGLE[1:], ("no_multiscale_brainmagick",)
    return SINGLE, JOINT


def read_scores(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ds, condition = row["dataset"], row["condition"]
            unit, value = int(row["unit_id"]), float(row["macro_acc"])
            if ds not in UNIT_COUNTS or not 0 <= value <= 1:
                raise ValueError(f"Unexpected dataset or Macro_Acc: {row}")
            expected_type = "split_seed" if ds == "LibriBrain" else "subject"
            if row["unit_type"] != expected_type or unit in groups[ds, condition]:
                raise ValueError(f"Incorrect unit type or duplicate unit: {row}")
            groups[ds, condition][unit] = value
    for ds, n in UNIT_COUNTS.items():
        single, joint = variants(ds)
        conditions = {FULL, *single, *joint, *(str(s) for s in SCALES)}
        if {condition for dataset, condition in groups if dataset == ds} != conditions:
            raise ValueError(f"Missing or unexpected condition for {ds}")
        full = groups[ds, FULL]
        if len(full) != n or (ds == "LibriBrain" and set(full) != set(range(42, 47))):
            raise ValueError(f"Incorrect set of evaluation units for {ds}")
        for condition in conditions:
            if set(groups[ds, condition]) != set(full):
                raise ValueError(f"Unmatched evaluation units for {ds}, {condition}")
        if any(abs(v - groups[ds, "100"][u]) > 1e-12 for u, v in full.items()):
            raise ValueError(f"Scores differ for the full model and 100% scaling: {ds}")
    return groups


def contrasts(ds):
    single, joint = variants(ds)
    for condition in single:
        yield "single_ablation", f"single_ablation_{ds}", FULL, condition
    for condition in joint:
        yield "joint_ablation", f"joint_ablation_{ds}", FULL, condition
    for low, high in zip(SCALES, SCALES[1:]):
        yield "scaling_adjacent", f"scaling_adjacent_{ds}", str(high), str(low)
    yield "scaling_endpoint", "100_vs_5_across_datasets", "100", "5"


def compare(groups):
    tests = []
    families = defaultdict(list)
    for ds in UNIT_COUNTS:
        for experiment, family, a, b in contrasts(ds):
            left, right = groups[ds, a], groups[ds, b]
            delta = [100 * (left[u] - right[u]) for u in sorted(left)]
            n = len(delta)
            mean = statistics.mean(delta)
            se = statistics.stdev(delta) / math.sqrt(n)
            if not se:
                raise ValueError(f"Zero paired variance for {ds}: {a} vs {b}")
            t_stat = mean / se
            ci_half = float(student_t.ppf(0.975, n - 1)) * se
            row = dict(dataset=ds, experiment=experiment, condition_a=a, condition_b=b,
                       n=n, df=n-1, mean_difference_pp=mean, t=t_stat,
                       p_raw=float(student_t.sf(t_stat, n-1)), ci95_low_pp=mean-ci_half,
                       ci95_high_pp=mean+ci_half, holm_family=family)
            tests.append(row)
            families[family].append(row)
    for family in families.values():
        adjusted = 0.0
        for i, row in enumerate(sorted(family, key=lambda r: r["p_raw"])):
            adjusted = max(adjusted, (len(family)-i) * row["p_raw"])
            row["p_holm"] = min(1.0, adjusted)
            row["family_size"] = len(family)
    return tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "unit_scores.csv")
    parser.add_argument("--output", type=Path, default=HERE / "paired_tests.csv")
    args = parser.parse_args()
    rows = compare(read_scores(args.input))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} comparisons to {args.output}")


if __name__ == "__main__":
    main()
