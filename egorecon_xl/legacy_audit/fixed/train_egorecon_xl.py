import argparse
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from egorecon_model import masked_mean, rotation_error_degrees
from egorecon_xl_data import ClipDataset
from egorecon_xl_model import EgoReconXL, count_parameters


def flatten_pairs(value):
    return value.flatten(0, 1)


def robust_flow_loss(prediction, target, valid):
    error = torch.linalg.vector_norm(prediction - target, dim=1, keepdim=True)
    return masked_mean(torch.sqrt(error.square() + 1e-4), valid), masked_mean(error, valid)


def compute_losses(outputs, batch):
    outputs = dict(outputs)
    for key in ["observed_flow", "depth", "layers", "log_variance", "visibility", "scene_flow", "camera_flow", "tissue_flow"]:
        outputs[key] = flatten_pairs(outputs[key])
    valid = flatten_pairs(batch["visible"]).float()
    depth_valid = valid * (flatten_pairs(batch["depth_mm"]) > 0)
    depth_error = (outputs["depth"] - flatten_pairs(batch["depth_mm"])) / 50.0
    depth_loss = masked_mean(depth_error.square(), depth_valid)
    observed_loss, observed_epe = robust_flow_loss(outputs["observed_flow"], flatten_pairs(batch["observed_flow_gt"]), valid)
    camera_loss, camera_epe = robust_flow_loss(outputs["camera_flow"], flatten_pairs(batch["camera_flow_gt"]), depth_valid)
    tissue_loss, tissue_epe = robust_flow_loss(outputs["tissue_flow"], flatten_pairs(batch["tissue_flow_gt"]), depth_valid)
    scene_loss, scene_epe = robust_flow_loss(outputs["scene_flow"], flatten_pairs(batch["scene_flow_world"]), valid)
    labels = torch.cat([
        flatten_pairs(batch["static_anchor"]),
        flatten_pairs(batch["deforming"]),
        flatten_pairs(batch["instrument"]),
    ], dim=1).long().argmax(dim=1).squeeze(1)
    class_weights = outputs["layers"].new_tensor([1.0, 20.0, 0.0])
    layer_loss = masked_mean(F.cross_entropy(outputs["layers"], labels, weight=class_weights, reduction="none"), valid)
    visibility_loss = F.binary_cross_entropy_with_logits(outputs["visibility"], valid)
    relative = flatten_pairs(batch["T_relative"])
    rotation_loss = rotation_error_degrees(outputs["rotation"].flatten(0, 1), relative[:, :3, :3]).mean()
    translation_loss = torch.linalg.vector_norm(outputs["translation"].flatten(0, 1) - relative[:, :3, 3], dim=-1).mean()
    variance_loss = 0.5 * (tissue_epe.detach().square() * torch.exp(-outputs["log_variance"]) + outputs["log_variance"])
    variance_loss = masked_mean(variance_loss, valid)
    static_count = flatten_pairs(batch["static_anchor"]).float().sum(dim=(1, 2, 3))
    anchor_domain = flatten_pairs(batch["static_anchor"]).float() + flatten_pairs(batch["deforming"]).float() + flatten_pairs(batch["instrument"]).float()
    valid_count = anchor_domain.sum(dim=(1, 2, 3)).clamp_min(1.0)
    anchor_target = (static_count / valid_count)[:, None]
    anchor_loss = F.binary_cross_entropy_with_logits(flatten_pairs(outputs["anchor_support"]), anchor_target)
    graph_smooth = (outputs["graph_offsets"][:, 2:] - 2 * outputs["graph_offsets"][:, 1:-1] + outputs["graph_offsets"][:, :-2]).square().mean()
    total = (
        observed_loss + camera_loss + tissue_loss + scene_loss + depth_loss + layer_loss
        + 0.1 * rotation_loss + 0.5 * translation_loss + 0.1 * visibility_loss
        + 0.05 * variance_loss + 0.1 * anchor_loss + 0.01 * graph_smooth
    )
    return {
        "total": total, "observed": observed_loss, "camera": camera_loss, "tissue": tissue_loss,
        "scene": scene_loss, "depth": depth_loss, "layers": layer_loss, "rotation": rotation_loss,
        "translation": translation_loss, "visibility": visibility_loss, "anchor": anchor_loss,
        "graph_smooth": graph_smooth, "observed_epe": observed_epe.detach(),
        "camera_epe": camera_epe.detach(), "tissue_epe": tissue_epe.detach(), "scene_epe": scene_epe.detach(),
        "depth_rmse": torch.sqrt(masked_mean((outputs["depth"] - flatten_pairs(batch["depth_mm"])).square(), depth_valid)).detach(),
    }


def save_checkpoint(path, model, optimizer, step, config, history):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
        "optimizer": optimizer.state_dict(), "step": step, "config": config, "history": history,
    }, temporary)
    os.replace(temporary, path)


def rotate_checkpoints(output, step, model, optimizer, config, history, keep=3):
    """滚动保存：带步号副本保留最近 keep 个（215M 参数模型单点≈2.4G，3 个≈7.2G），
    checkpoint.pt 作为最新副本的软链接（--resume 兼容）；更旧的自动删除防撑爆数据盘。"""
    named = output / f"checkpoint_step{step:07d}.pt"
    save_checkpoint(named, model, optimizer, step, config, history)
    link = output / "checkpoint.pt"
    link_tmp = output / "checkpoint.pt.tmp"
    if link_tmp.exists() or link_tmp.is_symlink():
        link_tmp.unlink()
    os.symlink(named.name, link_tmp)
    os.replace(link_tmp, link)
    for old in sorted(output.glob("checkpoint_step*.pt"))[:-keep]:
        old.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/egorecon_xl.yaml"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--train-scene", action="append")
    parser.add_argument("--test-scene", action="append")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_config = dict(config["model"])
    training = dict(config["training"])
    data_config = dict(config["data"])
    if args.smoke:
        training.update({"steps": 4, "batch_size": 1, "accumulation": 1, "workers": 0, "log_every": 1, "checkpoint_every": 2})
        data_config.update({"clip_length": 2, "image_size": [160, 128]})
        model_config.update({"pretrained": False, "solver_steps": 1})
    if args.steps is not None:
        training["steps"] = args.steps
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    seed = int(training["seed"]) + rank
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    data_root = args.data or Path(data_config["root"])
    train_scenes = args.train_scene or data_config["train_scenes"]
    test_scenes = args.test_scene or data_config["test_scenes"]
    dataset_args = {
        "versions": data_config["versions"], "clip_length": data_config["clip_length"],
        "window_stride": data_config["window_stride"], "image_size": data_config["image_size"],
    }
    train_dataset = ClipDataset(data_root, train_scenes, **dataset_args)
    test_dataset = ClipDataset(data_root, test_scenes, **dataset_args)
    sampler = DistributedSampler(train_dataset, shuffle=True, seed=training["seed"]) if distributed else None
    loader = DataLoader(
        train_dataset, batch_size=training["batch_size"], shuffle=sampler is None,
        sampler=sampler, num_workers=training["workers"], pin_memory=True,
        persistent_workers=training["workers"] > 0, drop_last=True,
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    model = EgoReconXL(**model_config).to(device)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"], fused=device.type == "cuda")
    start_step = 0
    history = []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model = model.module if distributed else model
        raw_model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint.get("step", 0)
        history = checkpoint.get("history", [])
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (args.output / "resolved_config.json").write_text(json.dumps({
            "model": model_config, "training": training, "data": data_config,
            "train_scenes": train_scenes, "test_scenes": test_scenes,
            "train_clips": len(train_dataset), "test_clips": len(test_dataset),
            "world_size": world_size, **count_parameters(model),
        }, indent=2), encoding="utf-8")
    step = start_step
    epoch = 0
    optimizer.zero_grad(set_to_none=True)
    use_bf16 = device.type == "cuda" and (
        torch.cuda.get_device_capability(device)[0] >= 8 or os.environ.get("EGORECON_FORCE_BF16") == "1"
    )
    while step < training["steps"]:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            teacher_flow = step < training["gt_flow_steps"]
            teacher_depth = step < training["gt_depth_steps"]
            sync = (step + 1) % training["accumulation"] == 0
            context = model.no_sync() if distributed and not sync else nullcontext()
            with context:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    outputs = model(
                        batch["image_k"], batch["intrinsic"], image_next=batch["image_next"],
                        observed_flow_gt=batch["observed_flow_gt"] if teacher_flow else None,
                        depth_gt=batch["depth_mm"] if teacher_depth else None,
                    )
                    losses = compute_losses(outputs, batch)
                    loss = losses["total"] / training["accumulation"]
                loss.backward()
            if sync:
                torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            if rank == 0 and step % training["log_every"] == 0:
                record = {"step": step, "teacher_flow": teacher_flow, "teacher_depth": teacher_depth, **{key: float(value) for key, value in losses.items()}}
                history.append(record)
                print(json.dumps(record), flush=True)
                with (args.output / "history.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record) + "\n")
            if rank == 0 and step % training["checkpoint_every"] == 0:
                rotate_checkpoints(args.output, step, model, optimizer, config, history,
                                   keep=int(training.get("checkpoint_keep", 3)))
            if step >= training["steps"]:
                break
        epoch += 1
    if rank == 0:
        raw_model = model.module if distributed else model
        raw_model.eval()
        metrics = {}
        with torch.no_grad():
            for batch in test_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    outputs = raw_model(batch["image_k"], batch["intrinsic"], image_next=batch["image_next"])
                    losses = compute_losses(outputs, batch)
                for key, value in losses.items():
                    metrics.setdefault(key, []).append(float(value))
        metrics = {key: float(np.mean(values)) for key, values in metrics.items()}
        # 终版轻量保存：仅权重无 optimizer（0.8G vs 2.4G），供推理/评测/部署使用
        torch.save({"model": raw_model.state_dict(), "step": step, "config": config,
                    "history": history, "metrics": metrics}, args.output / "model.pt")
        # 训练已完成，滚动断点与优化器状态可释放（保留最终断点用于续训校验）
        for old in sorted(args.output.glob("checkpoint_step*.pt"))[:-1]:
            old.unlink(missing_ok=True)
        (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2), flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
