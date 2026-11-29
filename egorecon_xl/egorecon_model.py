import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def masked_mean(values, valid):
    # Keep the pair axis aligned: [N,H,W] must not broadcast against [N,1,H,W].
    if values.ndim + 1 == valid.ndim and valid.shape[1] == 1:
        values = values.unsqueeze(1)
    if values.shape != valid.shape:
        valid = torch.broadcast_to(valid, values.shape)
    valid = valid.to(values.dtype)
    return (values * valid).sum() / valid.sum().clamp_min(1.0)


def warp_features(features, flow):
    batch, _, height, width = features.shape
    x = torch.linspace(-1.0, 1.0, width, device=features.device).view(1, 1, width).expand(batch, height, width)
    y = torch.linspace(-1.0, 1.0, height, device=features.device).view(1, height, 1).expand(batch, height, width)
    normalized_flow = flow.permute(0, 2, 3, 1).clone()
    normalized_flow[..., 0] *= 2.0 / (8 * width - 1)
    normalized_flow[..., 1] *= 2.0 / (8 * height - 1)
    grid = torch.stack([x, y], dim=-1) + normalized_flow
    return F.grid_sample(features, grid, mode="bilinear", align_corners=True)


class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.initial = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.context = nn.Conv2d(512, 128, kernel_size=1)

    def forward(self, image):
        x = self.initial(image)
        x = self.layer1(x)
        x = self.layer2(x)
        context = self.context(self.layer4(self.layer3(x)))
        context = F.interpolate(context, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x, context], dim=1)


class PixelHead(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(770, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
        )
        self.layers = nn.Conv2d(channels, 3, 1)
        self.log_variance = nn.Conv2d(channels, 1, 1)
        self.depth_residual = nn.Conv2d(channels, 1, 1)
        self.scene_flow = nn.Conv2d(channels, 3, 1)

    def forward(self, current, following, flow):
        difference = torch.abs(current - following)
        x = torch.cat([current, following, difference, flow], dim=1)
        x = self.trunk(x)
        return {
            "layers": self.layers(x),
            "log_variance": self.log_variance(x).clamp(-5.0, 5.0),
            "depth_residual": self.depth_residual(x),
            "scene_flow": 10.0 * self.scene_flow(x),
        }


class PoseHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 6))
        self.network[-1].weight.data.zero_()
        self.network[-1].bias.data.zero_()

    def forward(self, current, following):
        pooled = torch.cat([
            F.adaptive_avg_pool2d(current, 1).flatten(1),
            F.adaptive_max_pool2d(following, 1).flatten(1),
        ], dim=1)
        output = self.network(pooled)
        return output[:, :3], 20.0 * torch.tanh(output[:, 3:])


def skew_rotation(vector):
    # torch.matrix_exp 对 bf16 输入会返回非正交的废矩阵（部分批次直接 dtype 报错），
    # 旋转矩阵构造必须全程 FP32；调用方按需转回目标 dtype。
    vector = vector.float()
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    matrix = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(*vector.shape[:-1], 3, 3)
    return torch.matrix_exp(matrix)


def project_flow(points, rotation, translation, intrinsic):
    next_points = torch.einsum("bij,bnj->bni", rotation, points) + translation[:, None]
    z = next_points[..., 2].clamp_min(1e-4)
    u = intrinsic[:, 0, 0].view(-1, 1) * next_points[..., 0] / z + intrinsic[:, 0, 2].view(-1, 1)
    v = intrinsic[:, 1, 1].view(-1, 1) * next_points[..., 1] / z + intrinsic[:, 1, 2].view(-1, 1)
    return torch.stack([u, v], dim=-1), next_points


class DifferentiablePoseSolver(nn.Module):
    def __init__(self, steps=0):
        super().__init__()
        self.steps = steps

    def forward(self, depth, observed_flow, weights, intrinsic, seed_rotation, seed_translation, pixel_grid):
        rotation = seed_rotation
        translation = seed_translation
        batch = depth.shape[0]
        depth = depth.reshape(batch, -1, 1)
        observed_flow = observed_flow.permute(0, 2, 3, 1).reshape(batch, -1, 2)
        weights = weights.reshape(batch, -1)
        pixel_grid = pixel_grid.reshape(batch, -1, 2)
        normalized_grid = torch.stack([
            (pixel_grid[..., 0] - intrinsic[:, 0, 2, None]) / intrinsic[:, 0, 0, None],
            (pixel_grid[..., 1] - intrinsic[:, 1, 2, None]) / intrinsic[:, 1, 1, None],
        ], dim=-1)
        rays = torch.cat([normalized_grid, torch.ones_like(normalized_grid[..., :1])], dim=-1)
        weights = weights.to(depth.dtype)
        weights = weights * (weights > 0).sum(dim=1, keepdim=True) / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        points = depth * rays
        for _ in range(self.steps):
            predicted, next_points = project_flow(points, rotation, translation, intrinsic)
            residual = observed_flow - (predicted - pixel_grid)
            best_cost = ((residual.square().sum(dim=-1) * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)).detach()
            x = next_points[..., 0]
            y = next_points[..., 1]
            z = next_points[..., 2].clamp_min(1e-4)
            fx = intrinsic[:, 0, 0].view(-1, 1)
            fy = intrinsic[:, 1, 1].view(-1, 1)
            jacobian_rotation = -torch.stack([
                fx * x * y / z.square(), -fx * (1.0 + x.square() / z.square()), fx * y / z,
                fy * (1.0 + y.square() / z.square()), -fy * x * y / z.square(), -fy * x / z,
            ], dim=-1).reshape(*x.shape, 2, 3)
            jacobian_translation = torch.stack([
                fx / z, torch.zeros_like(z), -fx * x / z.square(),
                torch.zeros_like(z), fy / z, -fy * y / z.square(),
            ], dim=-1).reshape(*x.shape, 2, 3)
            jacobian = torch.cat([jacobian_rotation, jacobian_translation], dim=-1)
            hessian = torch.einsum("bnki,bnkj,bn->bij", jacobian, jacobian, weights)
            right = torch.einsum("bnki,bnk,bn->bi", jacobian, residual, weights)
            damping = 0.1 * torch.eye(6, device=depth.device)[None]
            delta = torch.linalg.solve(hessian + damping, right.unsqueeze(-1)).squeeze(-1)
            rotation_delta = delta[:, :3].clamp(-0.05, 0.05).to(rotation.dtype)
            translation_delta = delta[:, 3:].clamp(-1.0, 1.0).to(translation.dtype)
            base_rotation, base_translation = rotation, translation
            for scale in [1.0, 0.5, 0.25, 0.125, 0.0625]:
                # Jacobian is a left perturbation of the transformed 3D point.
                increment = skew_rotation(scale * rotation_delta)
                candidate_rotation = increment @ base_rotation
                candidate_translation = (increment @ base_translation.unsqueeze(-1)).squeeze(-1) + scale * translation_delta
                candidate_predicted, _ = project_flow(points, candidate_rotation, candidate_translation, intrinsic)
                candidate_residual = observed_flow - (candidate_predicted - pixel_grid)
                candidate_cost = (candidate_residual.square().sum(dim=-1) * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)
                accept = candidate_cost < best_cost
                rotation = torch.where(accept[:, None, None], candidate_rotation, rotation)
                translation = torch.where(accept[:, None], candidate_translation, translation)
                best_cost = torch.where(accept, candidate_cost.detach(), best_cost)
        predicted, _ = project_flow(points, rotation, translation, intrinsic)
        return rotation, translation, predicted - pixel_grid


class EgoReconModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = VideoEncoder()
        self.pixel_head = PixelHead()
        self.pose_head = PoseHead()
        self.solver = DifferentiablePoseSolver()

    def forward(self, image_k, image_next, intrinsic, observed_flow_gt=None, rotation_gt=None, translation_gt=None, depth_gt=None):
        if intrinsic.dim() == 2:
            intrinsic = intrinsic.unsqueeze(0)
        intrinsic = intrinsic.to(image_k.dtype)
        current = self.encoder(image_k)
        following = self.encoder(image_next)
        flow = F.avg_pool2d(observed_flow_gt, 8) if observed_flow_gt is not None else None
        following = warp_features(following, flow) if flow is not None else following
        outputs = self.pixel_head(current, following, flow)
        layers = outputs["layers"]
        weights = (layers[:, 0:1].sigmoid() + 0.05 * layers[:, 1:2].sigmoid()) * torch.exp(-outputs["log_variance"])
        batch, _, height, width = layers.shape
        x = (torch.arange(width, device=layers.device) * 8 + 3.5).view(1, 1, width).expand(batch, height, width)
        y = (torch.arange(height, device=layers.device) * 8 + 3.5).view(1, height, 1).expand(batch, height, width)
        grid = torch.stack([x, y], dim=-1)
        predicted_depth = torch.exp(outputs["depth_residual"] + 4.0).clamp(0.1, 500.0)
        solver_depth = predicted_depth if depth_gt is None else F.avg_pool2d(depth_gt.unsqueeze(1), 8)
        if depth_gt is None:
            solver_valid = (F.avg_pool2d(image_k.mean(dim=1, keepdim=True), 8) > -1.99).to(weights.dtype)
        else:
            solver_valid = (solver_depth > 0).to(weights.dtype)
        weights = weights * solver_valid
        seed_rotation, seed_translation = self.pose_head(current, following)
        seed_rotation = skew_rotation(seed_rotation)
        if rotation_gt is not None:
            seed_rotation = rotation_gt.to(image_k.dtype)
        if translation_gt is not None:
            seed_translation = translation_gt.to(image_k.dtype)
        rotation, translation, camera_flow = self.solver(
            solver_depth.permute(0, 2, 3, 1), flow, weights, intrinsic, seed_rotation, seed_translation, grid,
        )
        camera_flow = camera_flow * solver_valid.reshape(batch, -1, 1)
        camera_flow = camera_flow.permute(0, 2, 1).reshape(batch, 2, height, width)
        outputs.update({
            "depth": predicted_depth, "weights": weights, "camera_flow": camera_flow,
            "rotation": rotation, "translation": translation,
            "tissue_flow": flow - camera_flow,
        })
        return outputs


def rotation_error_degrees(predicted, target):
    # Autocast otherwise rounds the matrix product before the small-angle loss.
    with torch.autocast(device_type=predicted.device.type, enabled=False):
        relative = predicted.float().transpose(-1, -2) @ target.float()
        skew = torch.stack([
            relative[..., 2, 1] - relative[..., 1, 2],
            relative[..., 0, 2] - relative[..., 2, 0],
            relative[..., 1, 0] - relative[..., 0, 1],
        ], dim=-1)
        sine = 0.5 * torch.linalg.vector_norm(skew, dim=-1)
        cosine = 0.5 * (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0)
        return torch.rad2deg(torch.atan2(sine, cosine))
