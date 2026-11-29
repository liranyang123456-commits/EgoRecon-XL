import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from prepare_expanded_simulation import build_scenes as build_expanded_scenes


def run_command(command, log_path):
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def process_job(job_path, blender, device, rgb_samples, cleanup):
    sequence_dir = job_path.parent
    metrics_path = sequence_dir / "qa" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("pairing_pass") and metrics.get("reprojection_pass"):
            return f"SKIP {sequence_dir}"
    render_log = sequence_dir / "render.log"
    derive_log = sequence_dir / "derive.log"
    run_command([
        str(blender), "-b", "--python", "scripts/blender_render_sequence.py", "--",
        "--job", str(job_path), "--device", device, "--rgb-samples", str(rgb_samples), "--resume",
    ], render_log)
    run_command([sys.executable, "scripts/derive_ground_truth.py", str(sequence_dir)], derive_log)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not metrics.get("pairing_pass") or not metrics.get("reprojection_pass"):
        raise RuntimeError(f"Validation failed: {sequence_dir}")
    if cleanup:
        (sequence_dir / "vertices.npy").unlink(missing_ok=True)
    return f"DONE {sequence_dir}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/expanded_v1.yaml"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--blender", type=Path, default=Path("C:/Program Files/Blender Foundation/Blender 4.0/blender.exe"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--only")
    parser.add_argument("--shard")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("schema") == "large_v2":
        from large_simulation import build_scenes as build_large_scenes
        scenes = build_large_scenes(config)
    else:
        scenes = build_expanded_scenes(config)
    if args.shard:
        shard = config["shards"][args.shard]
        config["output"] = shard["output"]
        scenes = scenes[shard["scene_start"]:shard["scene_end"]]
    if args.only:
        scenes = [scene for scene in scenes if scene["scene_id"] == args.only]
    if not scenes:
        raise ValueError("No scenes selected")
    (root / config["output"]).mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        expected = [root / config["output"] / scene["scene_id"] / version / "job.json" for version in scene["versions"]]
        if not all(path.exists() for path in expected):
            command = [sys.executable, "scripts/prepare_expanded_simulation.py", "--config", str(args.config), "--only", scene["scene_id"]]
            if args.shard:
                command += ["--shard", args.shard]
            run_command(command, root / config["output"] / f"{scene['scene_id']}_prepare.log")
    jobs = sorted((root / config["output"]).glob("*/**/job.json"))
    if args.only:
        jobs = [path for path in jobs if path.parent.parent.name == args.only]
    workers = args.workers or config["render"]["workers"]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                process_job, path, args.blender, config["render"]["device"],
                config["render"]["rgb_samples"], config["render"]["cleanup_prepared_vertices"],
            )
            for path in jobs
        ]
        for future in futures:
            print(future.result(), flush=True)
    summary_root = root / config["output"] / args.only if args.only else root / config["output"]
    run_command([sys.executable, "scripts/derive_ground_truth.py", str(summary_root)], root / config["output"] / "derive_all.log")


if __name__ == "__main__":
    main()
