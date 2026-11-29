#!/usr/bin/env python3
"""
Major 3: Controlled Corrected-Data Multi-Seed & Single-Factor Ablation Runner.
Uses the exact nested config schema of source_camera_5000.json:
  - model: {..., solver_steps, scene_frame, ...}
  - training: {seed, optimizer_updates, batch_size, accumulation, save_updates, loss_weights, ...}
  - data: {clip_length, window_stride}

Launches three 1,000-update runs from the exact same verified 16-frame cache and 100k warm-start
as Source-cam 1000 (effective batch size = 8 clips/update via batch_size=4, accumulation=2):
  1. Source-1000-Seed2   : training.seed = 20261122 (multi-seed variance)
  2. Source-1000-NoSolver: model.solver_steps = 0 (isolates damped Gauss-Newton pose refinement)
  3. Source-1000-NoGraph : training.loss_weights.<graph_key> = 0.0 (auto-detected from retrain_losses.py)
"""
import argparse
import copy
import json
import re
import subprocess
from pathlib import Path


def detect_graph_loss_key(retrain_losses_path: Path) -> str:
    txt = retrain_losses_path.read_text(encoding="utf-8", errors="ignore")
    for cand in ["graph_smooth", "graph_transport", "graph", "nodal_smooth", "temporal_graph"]:
        if f'"{cand}"' in txt or f"'{cand}'" in txt:
            return cand
    m = re.search(r'["\']([a-zA-Z0-9_]*graph[a-zA-Z0-9_]*)["\']', txt)
    if m:
        return m.group(1)
    raise RuntimeError(f"Could not detect graph loss weight key in {retrain_losses_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=Path, default=Path("/data/egorecon/workspace/experiments/corrected_retraining_20261121"))
    ap.add_argument("--out_root", type=Path, default=Path("/data/egorecon/workspace/experiments/major3_ablations_20261123"))
    ap.add_argument("--python_bin", type=str, default="/data/miniconda/envs/torch/bin/python")
    ap.add_argument("--train_manifest", type=Path, default=None, help="Auto-detected from source_camera_run/run_manifest.json if omitted")
    ap.add_argument("--init_ckpt", type=Path, default=None, help="Auto-detected from source_camera_run/run_manifest.json if omitted")
    ap.add_argument("--only", type=str, default="all", help="Comma-separated: seed2,nosolver,nograph or all")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    code_dir = args.base_dir / "code"
    base_cfg = json.loads((code_dir / "source_camera_5000.json").read_text())
    src_run_manifest = json.loads((args.base_dir / "source_camera_run/run_manifest.json").read_text())
    graph_key = detect_graph_loss_key(code_dir / "retrain_losses.py")
    print(f"[INFO] Detected graph loss key in retrain_losses.py: {graph_key}")
    print(f"[INFO] source_camera_run/run_manifest.json keys: {list(src_run_manifest.keys())}")

    args.out_root.mkdir(parents=True, exist_ok=True)

    variants = {
        "seed2": ("Independent seed 20261122 (multi-seed stability)", {"training": {"seed": 20261122}}),
        "nosolver": ("Disable Gauss-Newton geometric solver (solver_steps=0)", {"model": {"solver_steps": 0}}),
        "nograph": (f"Disable camera-transport graph loss ({graph_key}=0.0)", {"training": {"loss_weights": {graph_key: 0.0}}}),
    }

    selected = list(variants.keys()) if args.only == "all" else [x.strip() for x in args.only.split(",")]
    for key in selected:
        desc, overrides = variants[key]
        run_dir = args.out_root / f"source_1000_{key}"
        run_dir.mkdir(parents=True, exist_ok=True)

        cfg = copy.deepcopy(base_cfg)
        cfg["training"]["optimizer_updates"] = 1000
        cfg["training"]["save_updates"] = [1000]
        # Identical effective batch size = 8 clips/update, faster on 80GB A100
        cfg["training"]["batch_size"] = 4
        cfg["training"]["accumulation"] = 2

        for section, vals in overrides.items():
            for k, v in vals.items():
                if isinstance(v, dict) and isinstance(cfg[section].get(k), dict):
                    cfg[section][k].update(v)
                else:
                    cfg[section][k] = v

        cfg_path = run_dir / f"config_{key}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))
        print(f"=== [Major 3] Prepared {key}: {desc} -> {cfg_path} ===")
        if args.dry_run:
            continue

        ckpt = run_dir / "checkpoint_update001000.pt"
        if not ckpt.exists():
            # Build exact CLI invocation mirroring source_camera_run/run_manifest.json
            train_py = code_dir / "train_corrected_xl.py"
            cmd = [args.python_bin, str(train_py), "--config", str(cfg_path), "--output-dir", str(run_dir)]
            if args.train_manifest:
                cmd += ["--manifest", str(args.train_manifest)]
            if args.init_ckpt:
                cmd += ["--init-checkpoint", str(args.init_ckpt)]
            print("[CMD]", " ".join(cmd))
            subprocess.run(cmd, check=True)
        else:
            print(f"[SKIP] Already trained: {ckpt}")


if __name__ == "__main__":
    main()
