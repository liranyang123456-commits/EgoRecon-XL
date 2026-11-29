import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torchvision.models import Swin_B_Weights, swin_b

from egorecon_model import DifferentiablePoseSolver, skew_rotation
from coordinate_geometry import coordinate_contract


def solver_pixel_grid(pairs, height, width, device):
    # Rendered Position AOVs project to integer raster index + 0.5 with the
    # original K. An 8x8 pool therefore has centre 8*j + mean(0..7) + .5 = 8*j+4.
    # Do not also subtract .5 from K: that would apply this correction twice.
    x = (torch.arange(width, device=device, dtype=torch.float32) * 8 + 4.0).view(1, 1, width).expand(pairs, height, width)
    y = (torch.arange(height, device=device, dtype=torch.float32) * 8 + 4.0).view(1, height, 1).expand(pairs, height, width)
    return torch.stack([x, y], dim=-1)


class SwinFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True, gradient_checkpoint=True):
        super().__init__()
        backbone = swin_b(weights=Swin_B_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = backbone.features
        self.norm = backbone.norm
        self.gradient_checkpoint = gradient_checkpoint

    def forward_frame(self, image):
        skips = []
        x = self.features[0](image)
        x = self.features[1](x)
        skips.append(x.permute(0, 3, 1, 2))
        x = self.features[2](x)
        x = self.features[3](x)
        skips.append(x.permute(0, 3, 1, 2))
        x = self.features[4](x)
        x = self.features[5](x)
        skips.append(x.permute(0, 3, 1, 2))
        x = self.features[6](x)
        x = self.features[7](x)
        skips.append(self.norm(x).permute(0, 3, 1, 2))
        return skips

    def forward(self, images):
        batch, frames = images.shape[:2]
        if self.gradient_checkpoint and self.training and torch.is_grad_enabled():
            features = [
                torch.utils.checkpoint.checkpoint(self.forward_frame, image, use_reentrant=False)
                for image in images.unbind(dim=1)
            ]
            return [torch.stack(level, dim=1) for level in zip(*features)]
        flat = images.flatten(0, 1)
        features = self.forward_frame(flat)
        return [level.unflatten(0, (batch, frames)) for level in features]


class FactorizedVideoTransformer(nn.Module):
    def __init__(self, dimension=768, spatial_layers=4, temporal_layers=8, max_frames=32):
        super().__init__()
        self.input = nn.Conv2d(1024, dimension, 1)
        self.spatial_position = nn.Parameter(torch.zeros(1, 16 * 20, dimension))
        self.temporal_position = nn.Parameter(torch.zeros(1, max_frames, dimension))
        self.spatial_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dimension, 12, dimension * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(spatial_layers)
        ])
        self.temporal_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dimension, 12, dimension * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(temporal_layers)
        ])
        self.norm = nn.LayerNorm(dimension)
        nn.init.trunc_normal_(self.spatial_position, std=0.02)
        nn.init.trunc_normal_(self.temporal_position, std=0.02)

    def run_blocks(self, tokens, blocks):
        for block in blocks:
            if self.training and torch.is_grad_enabled():
                tokens = torch.utils.checkpoint.checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        return tokens

    def forward(self, features):
        batch, frames = features.shape[:2]
        x = self.input(features.flatten(0, 1))
        _, channels, height, width = x.shape
        if height > 16 or width > 20 or frames > self.temporal_position.shape[1]:
            raise ValueError("Input exceeds positional embedding capacity")
        tokens = x.flatten(2).transpose(1, 2) + self.spatial_position[:, :height * width]
        tokens = self.run_blocks(tokens, self.spatial_blocks)
        tokens = tokens.unflatten(0, (batch, frames))
        tokens = tokens.permute(0, 2, 1, 3).reshape(batch * height * width, frames, channels)
        tokens = tokens + self.temporal_position[:, :frames]
        tokens = self.run_blocks(tokens, self.temporal_blocks)
        tokens = self.norm(tokens)
        tokens = tokens.reshape(batch, height, width, frames, channels).permute(0, 3, 4, 1, 2)
        return tokens


class LocalCorrelationVolume(nn.Module):
    def __init__(self, radius=4):
        super().__init__()
        self.radius = radius

    def forward(self, current, following):
        current = F.normalize(current, dim=1)
        following = F.normalize(following, dim=1)
        correlations = []
        for dy in range(-self.radius, self.radius + 1):
            for dx in range(-self.radius, self.radius + 1):
                shifted = torch.roll(following, shifts=(dy, dx), dims=(-2, -1))
                correlation = (current * shifted).mean(dim=1, keepdim=True)
                if dy > 0:
                    correlation[..., :dy, :] = 0
                elif dy < 0:
                    correlation[..., dy:, :] = 0
                if dx > 0:
                    correlation[..., :, :dx] = 0
                elif dx < 0:
                    correlation[..., :, dx:] = 0
                correlations.append(correlation)
        return torch.cat(correlations, dim=1)


class MotionDecoder(nn.Module):
    def __init__(self, dimension=768, graph_nodes=32, correlation_radius=4):
        super().__init__()
        self.correlation = LocalCorrelationVolume(correlation_radius)
        self.context8 = nn.Conv2d(dimension, 256, 1)
        self.context4 = nn.Conv2d(dimension, 128, 1)
        self.mid8 = nn.Conv2d(512, 256, 1)
        correlation_channels = (2 * correlation_radius + 1) ** 2
        self.trunk = nn.Sequential(
            nn.Conv2d(256 * 5 + correlation_channels, 384, 3, padding=1), nn.GELU(),
            nn.Conv2d(384, 384, 3, padding=1), nn.GELU(),
            nn.Conv2d(384, 384, 3, padding=1), nn.GELU(),
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(384 + 128 * 3, 256, 3, padding=1), nn.GELU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(256 + 32 + 6, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.GELU(),
        )
        self.image_guidance = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.GELU())
        self.observed_flow = nn.Conv2d(128, 2, 1)
        self.depth = nn.Conv2d(128, 1, 1)
        self.layers = nn.Conv2d(128, 3, 1)
        self.log_variance = nn.Conv2d(128, 1, 1)
        self.visibility = nn.Conv2d(128, 1, 1)
        self.scene_residual = nn.Conv2d(128, 3, 1)
        self.graph_weights = nn.Conv2d(128, graph_nodes, 1)
        nn.init.zeros_(self.observed_flow.weight)
        nn.init.zeros_(self.observed_flow.bias)
        nn.init.zeros_(self.scene_residual.weight)
        nn.init.zeros_(self.scene_residual.bias)

    def forward(self, images, skips, temporal):
        batch, frames = skips[0].shape[:2]
        current = [level[:, :-1].flatten(0, 1) for level in skips]
        following = [level[:, 1:].flatten(0, 1) for level in skips]
        context = temporal[:, :-1].flatten(0, 1)
        x8 = torch.cat([
            current[1], following[1], torch.abs(current[1] - following[1]),
            self.correlation(current[1], following[1]),
            F.interpolate(self.context8(context), size=current[1].shape[-2:], mode="bilinear", align_corners=False),
            F.interpolate(self.mid8(current[2]), size=current[1].shape[-2:], mode="bilinear", align_corners=False),
        ], dim=1)
        x8 = self.trunk(x8)
        x4 = torch.cat([
            F.interpolate(x8, size=current[0].shape[-2:], mode="bilinear", align_corners=False),
            current[0], following[0],
            F.interpolate(self.context4(context), size=current[0].shape[-2:], mode="bilinear", align_corners=False),
        ], dim=1)
        x4 = self.upsample(x4)
        current_images = images[:, :-1].flatten(0, 1)
        following_images = images[:, 1:].flatten(0, 1)
        full = torch.cat([
            F.interpolate(x4, size=current_images.shape[-2:], mode="bilinear", align_corners=False),
            self.image_guidance(current_images), current_images, following_images,
        ], dim=1)
        full = self.refine(full)
        return {
            "observed_flow": 50.0 * self.observed_flow(full),
            "depth": 1.0 + 100.0 * F.softplus(self.depth(full)),
            "layers": self.layers(full),
            "log_variance": self.log_variance(full).clamp(-5.0, 5.0),
            "visibility": self.visibility(full),
            "scene_residual": 2.0 * self.scene_residual(full),
            "graph_weights": self.graph_weights(full),
        }


class TemporalDeformationGraph(nn.Module):
    def __init__(self, dimension=768, nodes=32):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(nodes, dimension) * 0.02)
        self.attention = nn.MultiheadAttention(dimension, 12, batch_first=True)
        self.norm = nn.LayerNorm(dimension)
        # Each output is a displacement for ONE pair, expressed in that pair's
        # source camera axes. Absolute offsets from different camera frames
        # cannot be subtracted. No absolute ground-truth pose enters this head.
        self.pair_displacement = nn.Linear(2 * dimension, 3)
        nn.init.zeros_(self.pair_displacement.weight)
        nn.init.zeros_(self.pair_displacement.bias)

    def forward(self, temporal):
        batch, frames, channels, height, width = temporal.shape
        memory = temporal.flatten(0, 1).flatten(2).transpose(1, 2)
        queries = self.queries.unsqueeze(0).expand(batch * frames, -1, -1)
        features = self.attention(queries, memory, memory)[0]
        features = self.norm(features + queries).unflatten(0, (batch, frames))
        pairs = torch.cat([features[:, :-1], features[:, 1:]], dim=-1)
        return 5.0 * self.pair_displacement(pairs)


class PoseSequenceHead(nn.Module):
    def __init__(self, dimension=768, layers=4):
        super().__init__()
        self.position = nn.Parameter(torch.zeros(1, 32, dimension))
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dimension, 12, dimension * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(dimension)
        self.pose = nn.Sequential(nn.Linear(dimension * 2, dimension), nn.GELU(), nn.Linear(dimension, 6))
        self.keyframe = nn.Linear(dimension, 1)
        self.anchor_support = nn.Linear(dimension, 1)
        nn.init.zeros_(self.pose[-1].weight)
        nn.init.zeros_(self.pose[-1].bias)

    def forward(self, temporal):
        batch, frames = temporal.shape[:2]
        pooled = temporal.mean(dim=(-2, -1)) + self.position[:, :frames]
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                pooled = torch.utils.checkpoint.checkpoint(block, pooled, use_reentrant=False)
            else:
                pooled = block(pooled)
        pooled = self.norm(pooled)
        pair = torch.cat([pooled[:, :-1], pooled[:, 1:]], dim=-1)
        output = self.pose(pair)
        return {
            "rotation_vector": 0.1 * output[..., :3],
            "translation": 10.0 * output[..., 3:],
            "keyframe_score": self.keyframe(pooled),
            "anchor_support": self.anchor_support(pooled)[:, :-1],
        }


class EgoReconXL(nn.Module):
    def __init__(self, pretrained=True, dimension=768, spatial_layers=4, temporal_layers=8, pose_layers=4, graph_nodes=32, correlation_radius=4, solver_steps=2, gradient_checkpoint=True, scene_frame="source_camera"):
        super().__init__()
        self.coordinate_contract = coordinate_contract(scene_frame)
        self.scene_frame = scene_frame
        self.backbone = SwinFeatureExtractor(pretrained, gradient_checkpoint)
        self.temporal = FactorizedVideoTransformer(dimension, spatial_layers, temporal_layers)
        self.decoder = MotionDecoder(dimension, graph_nodes, correlation_radius)
        self.graph = TemporalDeformationGraph(dimension, graph_nodes)
        self.pose = PoseSequenceHead(dimension, pose_layers)
        self.solver = DifferentiablePoseSolver(solver_steps)

    def forward(self, images, intrinsic, image_next=None, observed_flow_gt=None, depth_gt=None):
        if not self.training and (observed_flow_gt is not None or depth_gt is not None):
            raise ValueError("Inference forbids ground-truth flow or depth inputs")
        if image_next is not None:
            images = torch.cat([images, image_next[:, -1:]], dim=1)
        batch, frames, _, image_height, image_width = images.shape
        intrinsic = intrinsic.to(images.dtype)
        skips = self.backbone(images)
        temporal = self.temporal(skips[-1])
        outputs = self.decoder(images, skips, temporal)
        graph_delta = self.graph(temporal)
        graph_weights = outputs["graph_weights"].softmax(dim=1)
        graph_flow = torch.einsum("bkhw,bkc->bchw", graph_weights, graph_delta.flatten(0, 1))
        outputs["scene_flow"] = outputs.pop("scene_residual") + graph_flow
        outputs["graph_displacements"] = graph_delta
        outputs["graph_weights"] = graph_weights
        outputs.update(self.pose(temporal))
        pairs = batch * (frames - 1)
        if observed_flow_gt is None:
            observed_flow = outputs["observed_flow"]
        else:
            observed_flow = observed_flow_gt.flatten(0, 1).to(images.dtype)
        solver_depth = F.avg_pool2d(outputs["depth"], 8)
        if depth_gt is not None:
            solver_depth = F.avg_pool2d(depth_gt.flatten(0, 1).to(images.dtype), 8)
        solver_flow = F.avg_pool2d(observed_flow, 8)
        probabilities = outputs["layers"].softmax(dim=1)
        weights = probabilities[:, :1] * outputs["visibility"].sigmoid()
        weights = F.avg_pool2d(weights, 8) * (solver_depth > 0)
        height, width = solver_flow.shape[-2:]
        grid = solver_pixel_grid(pairs, height, width, images.device)
        rotation = skew_rotation(outputs["rotation_vector"].flatten(0, 1))
        outputs["seed_rotation"] = rotation.unflatten(0, (batch, frames - 1))
        outputs["seed_translation"] = outputs["translation"]
        # A manifest may supply different intrinsics per pair. Never silently
        # replace all pairs' K by the first frame's calibration.
        if intrinsic.ndim != 4 or intrinsic.shape[:2] != (batch, frames - 1):
            raise ValueError("intrinsic must have shape B,pairs,3,3")
        intrinsic_pairs = intrinsic.flatten(0, 1).float()
        with torch.autocast(device_type=images.device.type, enabled=False):
            rotation, translation, camera_flow = self.solver(
                solver_depth.float().permute(0, 2, 3, 1), solver_flow.float(), weights.float(),
                intrinsic_pairs, rotation.float(),
                outputs["translation"].flatten(0, 1).float(), grid.float(),
            )
        camera_flow = camera_flow.permute(0, 2, 1).reshape(pairs, 2, height, width)
        # Solver grid, K and flow all use full-resolution pixel units.
        camera_flow = F.interpolate(camera_flow, size=(image_height, image_width), mode="bilinear", align_corners=False)
        outputs["camera_flow"] = camera_flow
        outputs["tissue_flow"] = observed_flow - camera_flow
        outputs["rotation"] = rotation.unflatten(0, (batch, frames - 1))
        outputs["translation"] = translation.unflatten(0, (batch, frames - 1))
        outputs["weights"] = weights
        outputs["observed_flow_input"] = observed_flow
        for key in ["observed_flow", "depth", "layers", "log_variance", "visibility", "scene_flow", "graph_weights", "camera_flow", "tissue_flow"]:
            outputs[key] = outputs[key].unflatten(0, (batch, frames - 1))
        outputs["scene_flow_" + self.scene_frame] = outputs["scene_flow"]
        return outputs


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"parameters": total, "trainable_parameters": trainable, "parameters_millions": total / 1e6}
