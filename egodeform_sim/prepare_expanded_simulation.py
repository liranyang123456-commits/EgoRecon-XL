import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from prepare_simulation import base_camera_pose, read_obj, rotation_y, smooth01


def rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def default_camera(primitive="static", temporal="smooth_point_to_point"):
    return {
        "carrier": "flexible",
        "primitive": primitive,
        "temporal_pattern": temporal,
        "translation_mm": 6.0 if primitive not in {"static", "yaw_pitch", "roll"} else 0.0,
        "rotation_deg": 5.0 if primitive != "static" else 0.0,
        "relation": "R0_independent",
    }


def default_tissue(cause="static", amplitude=0.0):
    kinematics = {
        "static": "K0_static",
        "global_rigid": "K1_rigid",
        "respiration": "K3_smooth_nonrigid",
        "peristalsis": "K4_local_nonrigid",
        "inflation": "K2_affine",
        "local_push": "K4_local_nonrigid",
        "centerline_shift": "K3_smooth_nonrigid",
        "pulsation": "K4_local_nonrigid",
        "bending": "K3_smooth_nonrigid",
        "torsion": "K3_smooth_nonrigid",
        "multi": "K4_local_nonrigid",
    }
    extent = "local" if cause in {"local_push", "pulsation"} else ("regional" if cause in {"peristalsis", "bending", "torsion"} else "full")
    return {
        "cause": cause,
        "kinematics": kinematics[cause],
        "extent": extent,
        "amplitude_mm": amplitude,
        "frequency_hz": 0.25,
        "wave_speed_mm_s": 12.0,
        "contact_time_s": 2.0,
        "relation": "R0_independent",
    }


def scene_from_parts(scene_id, camera, tissue, versions):
    return {"scene_id": scene_id, "camera": camera, "tissue": tissue, "versions": versions}


def build_scenes(config):
    scenes = [scene_from_parts("static_relative", default_camera(), default_tissue(), ["static_static"])]
    for item in config["camera_unit_tests"]:
        camera = default_camera(item["primitive"], item["temporal_pattern"])
        camera.update({key: item[key] for key in ["translation_mm", "rotation_deg"]})
        scenes.append(scene_from_parts(f"camera_{item['primitive']}", camera, default_tissue(), ["camera_only"]))
    for item in config["tissue_unit_tests"]:
        tissue = default_tissue(item["cause"], item["amplitude_mm"])
        for key in ["kinematics", "extent", "frequency_hz", "wave_speed_mm_s", "contact_time_s"]:
            if key in item:
                tissue[key] = item[key]
        scenes.append(scene_from_parts(f"tissue_{item['cause']}", default_camera(), tissue, ["tissue_only"]))
    for tissue_name in config["coupled_tissue_classes"]:
        amplitude = 4.0 if tissue_name == "local_push" else (1.0 if tissue_name == "pulsation" else 2.0)
        for camera_name in config["coupled_camera_classes"]:
            scenes.append(scene_from_parts(
                f"coupled_{tissue_name}_{camera_name}", default_camera(camera_name),
                default_tissue(tissue_name, amplitude), ["camera_only", "tissue_only", "both"],
            ))
    for item in config["related_cases"]:
        camera = default_camera(item["camera_primitive"])
        camera["relation"] = item["relation"]
        tissue = default_tissue(item["tissue_cause"], item["amplitude_mm"])
        tissue["relation"] = item["relation"]
        scenes.append(scene_from_parts(
            f"related_{item['relation']}_{item['tissue_cause']}", camera, tissue,
            ["camera_only", "tissue_only", "both"],
        ))
    for item in config["temporal_cases"]:
        camera = default_camera(item["camera_primitive"], item["temporal_pattern"])
        tissue = default_tissue(item["tissue_cause"], item["amplitude_mm"])
        scenes.append(scene_from_parts(
            f"temporal_{item['temporal_pattern']}_{item['tissue_cause']}", camera, tissue,
            ["camera_only", "tissue_only", "both"],
        ))
    for amplitude in config["amplitude_cases_mm"]:
        scenes.append(scene_from_parts(
            f"amplitude_peristalsis_{amplitude:.1f}mm", default_camera("lateral"),
            default_tissue("peristalsis", amplitude), ["camera_only", "tissue_only", "both"],
        ))
    for causes in config["multi_cause_cases"]:
        tissue = default_tissue("multi", 2.0)
        tissue["causes"] = [default_tissue(cause, 2.0 if cause != "local_push" else 4.0) for cause in causes]
        scenes.append(scene_from_parts(
            "multi_" + "_".join(causes), default_camera("mixed"), tissue,
            ["camera_only", "tissue_only", "both"],
        ))
    return scenes


def camera_trajectory(scene, frames, fps):
    config = scene["camera"]
    primitive = config["primitive"]
    pattern = config["temporal_pattern"]
    base = base_camera_pose()
    poses = []
    rng = np.random.default_rng(20261112)
    bounded_walk = 0.0
    for index in range(frames):
        time = index / fps
        progress = index / max(frames - 1, 1)
        if pattern == "smooth_point_to_point":
            progress = smooth01(progress)
        elif pattern == "stop_and_go":
            progress = smooth01(min(index / max(frames * 0.45, 1), 1.0))
        elif pattern == "periodic":
            progress = 0.5 * (1.0 - np.cos(2.0 * np.pi * 0.25 * time))
        elif pattern == "impulse":
            progress = float(index >= int(frames * 0.35))
        elif pattern == "tremor":
            progress = smooth01(progress) + 0.015 * np.sin(2.0 * np.pi * 10.0 * time)
        elif pattern == "drift":
            progress = 0.2 * progress
        elif pattern == "bounded_random_walk":
            bounded_walk = 0.98 * bounded_walk + 0.02 * rng.normal()
            progress = bounded_walk
        translation_mm = config["translation_mm"] * progress
        rotation_rad = np.deg2rad(config["rotation_deg"] * progress)
        translation_local = np.zeros(3)
        rotation_local = np.eye(3)
        if primitive == "lateral":
            translation_local[0] = translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive == "optical":
            translation_local[2] = translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive == "yaw_pitch":
            rotation_local = rotation_y(rotation_rad) @ rotation_x(0.5 * rotation_rad)
        elif primitive == "roll":
            rotation_local = rotation_z(rotation_rad)
        elif primitive == "orbit":
            translation_local[2] = translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive == "rcm":
            translation_local[2] = 0.5 * translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive == "forward_backward":
            translation_local[2] = translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive == "zigzag":
            translation_local[0] = translation_mm
            translation_local[2] = 0.5 * config["translation_mm"] * np.sin(2.0 * np.pi * 0.5 * time)
            rotation_local = rotation_y(rotation_rad)
        elif primitive == "mixed":
            translation_local[2] = translation_mm
            translation_local[0] = 0.35 * translation_mm
            rotation_local = rotation_y(rotation_rad)
        elif primitive != "static":
            raise ValueError(f"Unsupported camera primitive: {primitive}")
        relation = config.get("relation", "R0_independent")
        if relation == "R1_camera_driven_by_tissue":
            translation_local[2] += config["translation_mm"] * np.sin(2.0 * np.pi * 0.25 * time)
        elif relation == "R3_camera_follows_tissue":
            rotation_local = rotation_y(0.2 * np.sin(2.0 * np.pi * 0.2 * time)) @ rotation_local
        elif relation == "R4_same_frequency":
            translation_local[0] += 2.0 * np.sin(2.0 * np.pi * 0.25 * time)
        pose = np.eye(4)
        pose[:3, :3] = base[:3, :3] @ rotation_local
        pose[:3, 3] = base[:3, 3] + base[:3, :3] @ translation_local
        poses.append(pose)
    return np.stack(poses).astype(np.float64)


def deform_vertices(rest, tissue, frames, fps):
    cause = tissue["cause"]
    if cause == "multi":
        result = np.repeat(rest[None], frames, axis=0)
        for component in tissue["causes"]:
            result += deform_vertices(rest, component, frames, fps) - rest[None]
        return result.astype(np.float32)
    amplitude = tissue["amplitude_mm"]
    trajectories = []
    for index in range(frames):
        time = index / fps
        points = rest.copy()
        if cause == "respiration":
            phase = 2.0 * np.pi * tissue["frequency_hz"] * time
            points[:, 2] += amplitude * np.sin(phase)
            points[:, 1] += 0.15 * amplitude * np.sin(phase) * np.tanh(rest[:, 0] / 25.0)
        elif cause == "peristalsis":
            center = -45.0 + tissue["wave_speed_mm_s"] * time
            gaussian = np.exp(-0.5 * ((rest[:, 0] - center) / 12.0) ** 2)
            radial = rest[:, 1:3]
            direction = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
            points[:, 1:3] -= amplitude * gaussian[:, None] * direction
        elif cause == "inflation":
            phase = 2.0 * np.pi * tissue["frequency_hz"] * time
            radial = rest[:, 1:3]
            direction = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
            points[:, 1:3] += amplitude * np.sin(phase) * direction
        elif cause == "local_push":
            contact = np.array([8.0, 0.0, 0.0])
            distance = np.linalg.norm(rest - contact, axis=1)
            spatial = np.exp(-0.5 * (distance / 15.0) ** 2)
            temporal = smooth01((time - tissue["contact_time_s"]) / 0.25)
            points[:, 2] += amplitude * spatial * temporal
        elif cause == "global_rigid":
            points[:, 2] += amplitude * np.sin(2.0 * np.pi * tissue["frequency_hz"] * time)
        elif cause == "centerline_shift":
            phase = 2.0 * np.pi * tissue["frequency_hz"] * time
            points[:, 1] += amplitude * np.sin(rest[:, 0] / 30.0 + phase) * np.sin(phase)
            points[:, 2] += 0.4 * amplitude * np.cos(rest[:, 0] / 35.0 + phase) * np.sin(phase)
        elif cause == "pulsation":
            phase = 2.0 * np.pi * tissue["frequency_hz"] * time
            spatial = np.exp(-0.5 * ((rest[:, 0] - 8.0) / 10.0) ** 2)
            radial = rest[:, 1:3]
            direction = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
            points[:, 1:3] += amplitude * spatial[:, None] * np.sin(phase) * direction
        elif cause == "bending":
            phase = 2.0 * np.pi * tissue["frequency_hz"] * time
            points[:, 1] += amplitude * (rest[:, 0] / 60.0) ** 2 * np.sin(phase)
        elif cause == "torsion":
            phase = 2.0 * np.pi * tissue["frequency_hz"] * time
            angle = 0.02 * amplitude * (rest[:, 0] / 60.0) * np.sin(phase)
            y = rest[:, 1] * np.cos(angle) - rest[:, 2] * np.sin(angle)
            z = rest[:, 1] * np.sin(angle) + rest[:, 2] * np.cos(angle)
            points[:, 1] = y
            points[:, 2] = z
        elif cause != "static":
            raise ValueError(f"Unsupported tissue cause: {cause}")
        trajectories.append(points)
    trajectories = np.stack(trajectories).astype(np.float32)
    if "static_fraction_target" in tissue:
        order = np.argsort(rest[:, 0])
        count = int(round(tissue["static_fraction_target"] * len(order)))
        static_indices = order[:count]
        trajectories[:, static_indices] = rest[static_indices]
    return trajectories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/expanded_v1.yaml"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--only")
    parser.add_argument("--shard")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("schema") == "large_v2":
        from large_simulation import build_scenes as build_large_scenes
        scenes = build_large_scenes(config)
    else:
        scenes = build_scenes(config)
    if args.shard:
        shard = config["shards"][args.shard]
        config["output"] = shard["output"]
        scenes = scenes[shard["scene_start"]:shard["scene_end"]]
    for scene_index, scene in enumerate(scenes):
        scene["mesh_index"] = scene_index
    if args.only:
        scenes = [scene for scene in scenes if scene["scene_id"] == args.only]
    if not scenes:
        raise ValueError("No scenes selected")
    output_root = root / config["output"]
    frames = config["frames_per_sequence"]
    fps = config["fps"]
    width, height = config["resolution"]
    focal = width / (2.0 * np.tan(np.deg2rad(70.0) / 2.0))
    intrinsic = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    for scene in scenes:
        mesh_path = root / config["mesh_pool"][scene["mesh_index"] % len(config["mesh_pool"])]
        vertices, faces = read_obj(mesh_path)
        rest = vertices - vertices.mean(axis=0, keepdims=True)
        moving_vertices = deform_vertices(rest, scene["tissue"], frames, fps)
        moving_poses = camera_trajectory(scene, frames, fps)
        for version in scene["versions"]:
            if version == "camera_only":
                frame_vertices = np.repeat(rest[None], frames, axis=0)
                frame_poses = moving_poses
            elif version == "tissue_only":
                frame_vertices = moving_vertices
                frame_poses = np.repeat(moving_poses[:1], frames, axis=0)
            elif version == "static_static":
                frame_vertices = np.repeat(rest[None], frames, axis=0)
                frame_poses = np.repeat(moving_poses[:1], frames, axis=0)
            else:
                frame_vertices = moving_vertices
                frame_poses = moving_poses
            sequence_dir = output_root / scene["scene_id"] / version
            sequence_dir.mkdir(parents=True, exist_ok=True)
            np.save(sequence_dir / "vertices.npy", frame_vertices)
            np.save(sequence_dir / "poses.npy", frame_poses)
            np.save(sequence_dir / "rest_vertices.npy", rest)
            np.save(sequence_dir / "faces.npy", faces)
            np.save(sequence_dir / "intrinsic.npy", intrinsic)
            job = {
                "scene_id": scene["scene_id"], "version": version, "frames": frames,
                "fps": fps, "resolution": [width, height], "sequence_dir": str(sequence_dir),
                "labels": {"camera": scene["camera"], "tissue": scene["tissue"], "imaging": scene.get("imaging", "clean")},
                "mesh": str(mesh_path), "paired_versions": config["paired_versions"],
            }
            (sequence_dir / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
            (sequence_dir / "config.yaml").write_text(yaml.safe_dump(job, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"Prepared {scene['scene_id']} using {mesh_path.name}", flush=True)
    print(f"Prepared {len(scenes)} base scenes")


if __name__ == "__main__":
    main()
