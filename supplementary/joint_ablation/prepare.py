"""Prepare joint ablations from the four dataset projects in this checkout."""
import argparse
import copy
import json
import shutil
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PROJECTS = {"pku": "VAD_pkueeg_final", "spar": "VAD_SparKULee",
            "sem": "VAD_SEM4Lang", "libri": "VAD_MEG_NIPS"}
CLASSES = {"no_spatial_multiscale": "NoSpatialMultiscale",
           "no_spatial_brainmagick": "NoSpatialBrainMagick",
           "no_multiscale_brainmagick": "NoMultiscaleBrainMagick",
           "no_spatial_multiscale_brainmagick": "NoSpatialMultiscaleBrainMagick"}


def replace_once(path, old, new):
    source = path.read_text(encoding="utf-8")
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one native integration point in {path}: {old}")
    path.write_text(source.replace(old, new), encoding="utf-8")


def install(src, dst, variants, train_name):
    for srcfile in (src / "speech_code").rglob("*.py"):
        dstfile = dst / srcfile.relative_to(src)
        dstfile.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(srcfile, dstfile)
    if (src / "ch_types.npz").is_file():
        shutil.copyfile(src / "ch_types.npz", dst / "ch_types.npz")
    modules = dst / "speech_code/models/my_modules"
    with (modules / "BrainNetwork_v7_ablation.py").open("a", encoding="utf-8") as stream:
        stream.write("\n" + (HERE / "joint_models.py").read_text(encoding="utf-8"))
    reg = modules / "utils.py"
    imports = "    BrainMagic_NoSubjectAttn, BrainMagic_NoShortConv, BrainMagic_NoFeatureEncoder,"
    replace_once(reg, imports, imports + "\n    " + ", ".join(CLASSES[v] for v in variants) + ",")
    key = "    constructors = {"
    replace_once(reg, key, key + "\n" + "\n".join(f'        "{v}": {CLASSES[v]},' for v in variants))
    train = dst / "speech_code" / train_name
    key = "    model_source_files = {"
    replace_once(train, key, key + "\n" + "\n".join(
        f'        "{v}": "speech_code/models/my_modules/BrainNetwork_v7_ablation.py",' for v in variants))
    key = "    with open(config_save_path, 'w') as f:"
    replace_once(train, key, "    from joint_protocol import verify\n    verify(config)\n" + key)
    shutil.copyfile(HERE / "protocol.py", train.parent / "joint_protocol.py")


def dump(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def load_base(src, dst):
    native_config = Path("configs/speech/my_run/config.yaml")
    cfg = yaml.safe_load((src / native_config).read_text(encoding="utf-8"))
    for entries in cfg["data"]["datasets"].values():
        for entry in entries:
            for opts in entry.values():
                for key in ("data_path", "label_path"):
                    if key in opts:
                        opts[key] = str((src / Path(opts[key]).expanduser()).resolve())
    # The per-subject checkpoint evaluation reopens this fixed native filename.
    (dst / native_config).parent.mkdir(parents=True)
    dump(dst / native_config, cfg)
    return cfg


def prepare(repo, work):
    protocols = json.loads((HERE / "protocols.json").read_text(encoding="utf-8"))
    work.mkdir(parents=True, exist_ok=False)
    jobs = []
    for dataset, project in PROJECTS.items():
        src = repo / project
        dst = work / "src" / project
        cfg_dir = src / "configs/speech/my_run"
        sweep = yaml.safe_load((cfg_dir / "model_sweep.yaml").read_text(encoding="utf-8"))
        proto = protocols[dataset]
        settings = proto["settings"]
        if not (settings["model"] == sweep["brain_magic_speech_v7"] == sweep["brain_magic_no_short_conv"]):
            raise ValueError(f"Native model sweep disagrees with the original configuration: {dataset}")
        variants = list(CLASSES) if dataset != "libri" else ["no_multiscale_brainmagick"]
        train_name = "train.py" if dataset == "libri" else "train_v1.py"
        install(src, dst, variants, train_name)
        base = load_base(src, dst)
        for variant in variants:
            for seed_key, split in sorted(proto["splits"].items(), key=lambda x: int(x[0])):
                seed = int(seed_key)
                out = work / "results" / dataset / variant / f"split_{seed}"
                out.mkdir(parents=True)
                cfg = copy.deepcopy(base)
                cfg.update({k: settings[k] for k in ("trainer", "optimizer", "loss")})
                cfg["model"] = {variant: settings["model"]}
                g = cfg["general"]
                g.update(settings["general"])
                g.update(model_name=variant, output_path=str(out / "native"), split_seed=seed)
                dump(out / "input.yaml", cfg)
                dump(out / "search.yaml", {'("general", "seed")': [g["seed"]]})
                jobs.append(dict(dataset=dataset, variant=variant, split_seed=seed, project=project,
                                 train="speech_code/" + train_name, **split))
    (work / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(jobs)} tasks in {work}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="new directory on shared storage")
    parser.add_argument("--repository", default=HERE.parents[1], type=Path)
    args = parser.parse_args()
    prepare(args.repository.resolve(), args.work_dir.resolve())
