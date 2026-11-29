"""Fresh optimizer corrected-data continuation; never opens held-out test data.

Budget and teacher schedules are optimizer updates, not microbatches. Config is
JSON. Checkpoints preserve data/code provenance and explicit coordinate meaning.
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from coordinate_geometry import coordinate_contract, digest_json, sha256_file
from egorecon_xl_data import CorrectedClipDataset
from egorecon_xl_model import EgoReconXL, count_parameters
from retrain_losses import compute_losses

RESET_PREFIXES = ("decoder.scene_residual.", "decoder.graph_weights.", "graph.nodes.",
                  "graph.offsets.", "graph.pair_displacement.")


def warm_start(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    old = checkpoint.get("model", checkpoint)
    if not isinstance(old, dict):
        raise ValueError("Warmstart checkpoint is not a state dict")
    current = model.state_dict()
    compatible = {}
    excluded = []
    for name, value in old.items():
        name = name.removeprefix("module.")
        if name.startswith(RESET_PREFIXES):
            excluded.append(name)
            continue
        if name not in current or current[name].shape != value.shape:
            raise ValueError("Unexpected non-3D checkpoint incompatibility: " + name)
        compatible[name] = value
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    if unexpected or any(not name.startswith(RESET_PREFIXES) for name in missing):
        raise ValueError("Incomplete non-3D warmstart: " + str((missing, unexpected)))
    return {"checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_path": str(checkpoint_path), "legacy_step_counter": checkpoint.get("step"),
            "loaded_parameter_tensors": len(compatible), "excluded_old_3d_tensors": excluded,
            "fresh_parameter_tensors": list(missing), "optimizer": "fresh_AdamW_no_restored_moments",
            "description": "corrected-data continuation from warmstarted non-3D network; 3D output heads reset"}


def tensor_state_digest(model, prefixes=None):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if prefixes is not None and not name.startswith(prefixes):
            continue
        digest.update(name.encode())
        digest.update(str(tensor.shape).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(path, model, optimizer, run, optimizer_updates, global_microstep, samples_seen):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "optimizer_updates": optimizer_updates, "global_microstep": global_microstep,
                "samples_seen": samples_seen, "coordinate_contract": model.coordinate_contract,
                "run": run, "config": {"model": run["model"], "training": run["training"]}}, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--warmstart", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    training, model_config = dict(config["training"]), dict(config["model"])
    scene_frame = model_config.get("scene_frame", "source_camera")
    budget = int(training["optimizer_updates"])
    accumulation = int(training.get("accumulation", 1))
    if budget < 1 or accumulation < 1 or int(training["batch_size"]) < 1:
        raise ValueError("Budget/batch/accumulation must be positive")
    milestones = sorted(set(int(x) for x in training.get("save_updates", []) + [budget]))
    if min(milestones) < 1 or max(milestones) > budget:
        raise ValueError("Checkpoint milestone exceeds fixed training budget")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a fresh empty output directory; implicit resume/overwrite is forbidden")
    args.output.mkdir(parents=True, exist_ok=True)
    seed = int(training["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Same seed and loader-generator seed are used in both coordinate arms.
    dataset = CorrectedClipDataset(args.data, args.manifest, scene_frame=scene_frame,
                                   clip_length=int(config["data"].get("clip_length", 8)),
                                   window_stride=int(config["data"].get("window_stride", 1)),
                                   training=True, verify_hashes=True)
    generator = torch.Generator().manual_seed(seed)
    if len(dataset) < int(training["batch_size"]):
        raise ValueError("Training dataset cannot fill one configured microbatch")
    loader = DataLoader(dataset, batch_size=int(training["batch_size"]), shuffle=True,
                        generator=generator, num_workers=int(training.get("workers", 0)),
                        pin_memory=True, drop_last=True,
                        persistent_workers=int(training.get("workers", 0)) > 0)
    model_config["pretrained"] = False
    model = EgoReconXL(**model_config)
    initialization = warm_start(model, args.warmstart)
    initialization["full_initialized_state_sha256"] = tensor_state_digest(model)
    initialization["reset_3d_heads_sha256"] = tensor_state_digest(model, RESET_PREFIXES)
    device = torch.device(args.device)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]),
                                  weight_decay=float(training.get("weight_decay", .01)))
    script_root = Path(__file__).resolve().parent
    run = {"schema": "corrected-coordinate-retraining-v1", "coordinate_contract": coordinate_contract(scene_frame),
           "model": model_config, "training": training, "data": config["data"],
           "manifest_path": str(args.manifest), "manifest_sha256": dataset.manifest["manifest_sha256"],
           "manifest_file_sha256": sha256_file(args.manifest), "data_root": str(args.data),
           "training_pair_count": dataset.pair_count, "training_clip_count": len(dataset),
           "initialization": initialization, "heldout_policy": "c2 regions never opened by training process",
           "code_sha256": {path.name: sha256_file(path) for path in sorted(script_root.glob("*.py"))},
           "seed": seed, "optimizer_update_budget": budget, "microbatch_accumulation": accumulation,
           "teacher_schedule_units": "optimizer_updates", **count_parameters(model)}
    (args.output / "run_manifest.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    (args.output / "training_manifest_snapshot.json").write_text(json.dumps(dataset.manifest, indent=2), encoding="utf-8")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    iterator = iter(loader)
    microstep = 0
    samples_seen = 0
    started = time.monotonic()
    history = args.output / "history.jsonl"
    order_digest = hashlib.sha256()
    for update in range(1, budget + 1):
        optimizer.zero_grad(set_to_none=True)
        aggregate = {}
        teacher_flow = update <= int(training.get("gt_flow_optimizer_updates", 0))
        teacher_depth = update <= int(training.get("gt_depth_optimizer_updates", 0))
        # Fixed microbatch count even when crossing an epoch boundary.
        for _ in range(accumulation):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            # Include actual RGB in order audit to distinguish identical frame IDs
            # from different sequences without returning path strings to the GPU.
            order_digest.update(batch["image_k"].numpy().tobytes())
            order_digest.update(batch["frame_indices"].numpy().tobytes())
            samples_seen += batch["image_k"].shape[0]
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(batch["image_k"], batch["intrinsic"], image_next=batch["image_next"],
                                observed_flow_gt=batch["observed_flow_gt"] if teacher_flow else None,
                                depth_gt=batch["depth_mm"] if teacher_depth else None)
            # Geometry losses stay FP32, independent of mixed precision decoder.
            losses = compute_losses(outputs, batch, scene_frame, training.get("loss_weights"))
            if not torch.isfinite(losses["total"]):
                raise FloatingPointError("Nonfinite loss at optimizer update " + str(update))
            (losses["total"] / accumulation).backward()
            for key, value in losses.items():
                aggregate[key] = aggregate.get(key, 0.0) + float(value.detach()) / accumulation
            microstep += 1
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training.get("gradient_clip", 1.)), error_if_nonfinite=True)
        optimizer.step()
        if update % int(training.get("log_every_updates", 10)) == 0 or update in milestones or update == 1:
            record = {"optimizer_updates": update, "global_microstep": microstep, "samples_seen": samples_seen,
                      "teacher_flow": teacher_flow, "teacher_depth": teacher_depth,
                      "gradient_norm": float(grad_norm), "elapsed_seconds": time.monotonic() - started,
                      "training_order_sha256": order_digest.hexdigest(), **aggregate}
            print(json.dumps(record, allow_nan=False), flush=True)
            with history.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        if update in milestones:
            save_checkpoint(args.output / f"checkpoint_update{update:06d}.pt", model, optimizer, run, update, microstep, samples_seen)
    final = {"status": "complete", "optimizer_updates": budget, "global_microstep": microstep,
             "expected_global_microstep": budget * accumulation, "samples_seen": samples_seen,
             "training_order_sha256": order_digest.hexdigest(), "elapsed_seconds": time.monotonic() - started,
             "final_checkpoint": f"checkpoint_update{budget:06d}.pt", "final_training_metrics": aggregate,
             "heldout_evaluation": "not run by training process"}
    assert microstep == budget * accumulation
    (args.output / "training_complete.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
