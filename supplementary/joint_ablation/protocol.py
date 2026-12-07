"""Canonical, relocatable signature of the native paper evaluation protocol."""
import hashlib
import json
import os


def signature(config):
    def portable(x):
        if isinstance(x, dict):
            return {k: portable(v) for k, v in x.items() if k not in ("data_path", "label_path")}
        if isinstance(x, (tuple, list)):
            return [portable(v) for v in x]
        return x

    keys = ("seed", "split_seed", "threshold", "loss_type", "split_protocol",
            "split_strategy", "split_fold", "pretrain_subjects", "split_story_audit",
            "best_model_metrics", "margin_weight")
    protocol = {k: portable(config[k]) for k in ("data", "loss", "trainer", "optimizer")}
    protocol["general"] = {k: config["general"].get(k) for k in keys}
    protocol["model_options"] = list(config["model"].values())
    blob = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def verify(config):
    expected = os.environ["SMTNET_PROTOCOL_SHA256"]
    actual = signature(config)
    if actual != expected:
        raise RuntimeError(f"Native split or training settings do not match the paper: {actual} != {expected}")
    if os.environ.get("SMTNET_PREFLIGHT") == "1":
        raise SystemExit(0)
