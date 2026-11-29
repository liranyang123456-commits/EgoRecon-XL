import numpy as np
import torch


def smooth01(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def deform_points(points, tissue, time, backend="numpy"):
    if backend == "torch":
        xp = torch
        amplitude = torch.as_tensor(tissue["amplitude_mm"], dtype=points.dtype, device=points.device)
        frequency = tissue.get("frequency_hz", 0.25)
        cause = tissue["cause"]
        result = points.clone()
        if cause == "static":
            return result
        if cause == "multi":
            for component in tissue["causes"]:
                result = result + deform_points(points, component, time, backend) - points
            return result
        if cause == "respiration":
            phase = torch.as_tensor(2.0 * xp.pi * frequency * time, dtype=points.dtype, device=points.device)
            result[:, 2] += amplitude * xp.sin(phase)
            result[:, 1] += 0.15 * amplitude * xp.sin(phase) * xp.tanh(points[:, 0] / 25.0)
        elif cause == "peristalsis":
            center = -45.0 + tissue.get("wave_speed_mm_s", 12.0) * time
            gaussian = xp.exp(-0.5 * ((points[:, 0] - center) / 12.0) ** 2)
            radial = points[:, 1:3]
            direction = radial / xp.clamp(xp.linalg.norm(radial, dim=1, keepdim=True), min=1e-6)
            result[:, 1:3] -= amplitude * gaussian[:, None] * direction
        elif cause == "inflation":
            phase = torch.as_tensor(2.0 * xp.pi * frequency * time, dtype=points.dtype, device=points.device)
            radial = points[:, 1:3]
            direction = radial / xp.clamp(xp.linalg.norm(radial, dim=1, keepdim=True), min=1e-6)
            result[:, 1:3] += amplitude * xp.sin(phase) * direction
        elif cause == "local_push":
            contact = torch.as_tensor([8.0, 0.0, 0.0], dtype=points.dtype, device=points.device)
            distance = xp.linalg.norm(points - contact, dim=1)
            spatial = xp.exp(-0.5 * (distance / 15.0) ** 2)
            temporal = np.clip((time - tissue.get("contact_time_s", 2.0)) / 0.25, 0.0, 1.0)
            temporal = temporal * temporal * (3.0 - 2.0 * temporal)
            result[:, 2] += amplitude * spatial * temporal
        elif cause == "global_rigid":
            phase = torch.as_tensor(2.0 * xp.pi * frequency * time, dtype=points.dtype, device=points.device)
            result[:, 2] += amplitude * xp.sin(phase)
        elif cause == "centerline_shift":
            phase = torch.as_tensor(2.0 * xp.pi * frequency * time, dtype=points.dtype, device=points.device)
            result[:, 1] += amplitude * xp.sin(points[:, 0] / 30.0 + phase) * xp.sin(phase)
            result[:, 2] += 0.4 * amplitude * xp.cos(points[:, 0] / 35.0 + phase) * xp.sin(phase)
        elif cause == "pulsation":
            phase = torch.as_tensor(2.0 * xp.pi * frequency * time, dtype=points.dtype, device=points.device)
            spatial = xp.exp(-0.5 * ((points[:, 0] - 8.0) / 10.0) ** 2)
            radial = points[:, 1:3]
            direction = radial / xp.clamp(xp.linalg.norm(radial, dim=1, keepdim=True), min=1e-6)
            result[:, 1:3] += amplitude * spatial[:, None] * xp.sin(phase) * direction
        elif cause == "bending":
            phase = torch.as_tensor(2.0 * xp.pi * frequency * time, dtype=points.dtype, device=points.device)
            result[:, 1] += amplitude * (points[:, 0] / 60.0) ** 2 * xp.sin(phase)
        elif cause == "torsion":
            phase = torch.as_tensor(2.0 * xp.pi * frequency * time, dtype=points.dtype, device=points.device)
            angle = 0.02 * amplitude * (points[:, 0] / 60.0) * xp.sin(phase)
            result[:, 1] = points[:, 1] * xp.cos(angle) - points[:, 2] * xp.sin(angle)
            result[:, 2] = points[:, 1] * xp.sin(angle) + points[:, 2] * xp.cos(angle)
        else:
            raise ValueError(f"Unsupported tissue cause: {cause}")
        return result
    raise ValueError("Only the torch backend is enabled")


def inverse_deform_points(points, tissue, time, iterations=3):
    estimate = points.clone()
    for _ in range(iterations):
        estimate = points - (deform_points(estimate, tissue, time, "torch") - estimate)
    return estimate
