"""Inspect frozen Sheep15 checkpoints and matching validation-selected thresholds."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source
    config = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    with (source / "thresholds.csv").open(encoding="utf-8", newline="") as handle:
        thresholds = list(csv.DictReader(handle))
    rows = []
    for fold, seed, variant in itertools.product(config["cameras"], config["seeds"], ["A1", "A2", "A5", "P6"]):
        checkpoint = source / "local" / f"{fold}_{seed}_{variant}.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state, stats = payload["state"], payload["stats"]
        assert payload["cam"] == fold and payload["seed"] == seed
        assert all(mean.numel() == scale.numel() == dim and scale.min() > 0
                   for (mean, scale), dim in zip(stats, (31, 13)))
        assert tuple(state["state.0.weight"].shape) == (128, 31)
        assert tuple(state["state.2.weight"].shape) == (64, 128)
        if variant != "A5":
            assert tuple(state["value.0.weight"].shape) == (64, 77)
        key = f"{fold}_{seed}_{variant}_TES_True"
        configured = {row["rule"]: json.loads(row["thresholds"]) for row in thresholds
                      if row["file"] == key and row["scope"] == "all" and float(row["tol"]) == 0.03}
        assert configured
        rows.append(dict(filename=checkpoint.name, fold=fold, seed=seed, variant=variant,
                         sha256=digest(checkpoint), bytes=checkpoint.stat().st_size,
                         parameters=sum(parameter.numel() for parameter in state.values()),
                         state_dimension=31, action_dimension=13,
                         source_aggregate_constants=json.dumps(payload["means"]),
                         thresholds=json.dumps(configured, sort_keys=True)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "source_checkpoints.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    files = [source / name for name in ("environment.py", "learn_sheep.py", "replay.py", "protocol.json",
                                       "thresholds.csv", "folds.csv", "rig_all_steps.csv")]
    files.append(source.parent / "teg_plannet_formal/src/teg_plannet.py")
    files.extend(source.parent / "sheep15_laptop" / name for name in
                 ("choose.py", "math_sampling.py", "masked.py", "v2.json"))
    (args.output / "source_versions.json").write_text(json.dumps({
        path.relative_to(source.parent).as_posix(): digest(path) for path in files
    }, indent=2) + "\n", encoding="utf-8")
    with (source / "folds.csv").open(encoding="utf-8", newline="") as handle:
        folds = list(csv.DictReader(handle))
    by_video = {}
    for cache in sorted((source / "local").glob("*.multi.pt")):
        state, _, risk, gain = torch.load(cache, map_location="cpu", weights_only=True)
        by_video[cache.name] = (state[:, :3].argmax(1), risk, gain)
    assert len(by_video) == 15
    constants = []
    for fold in folds:
        available = [values for name, values in by_video.items()
                     if name[:3] in fold["train"].split()]
        for task_index, task in enumerate(["existence", "count", "location"]):
            risks = torch.cat([r[j == task_index] for j, r, _ in available])
            gains = torch.cat([g[j == task_index] for j, _, g in available])
            row = dict(fold=fold["test"], task=task, training_states=len(risks),
                       R=float(risks[:, 0].mean()), I=float(risks[:, 1].mean()))
            for step in range(gains.shape[2]):
                values = gains[:, :, step]
                row[f"G{step + 1}"] = float(values[torch.isfinite(values)].mean())
            constants.append(row)
    with (args.output / "source_task_constants.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(constants[0]))
        writer.writeheader()
        writer.writerows(constants)


if __name__ == "__main__":
    main()
