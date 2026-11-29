"""Losses in native pixels/mm with pair-specific masks and uncertainty."""
import torch
import torch.nn.functional as F


def masked_mean(values, valid):
    valid = valid.bool()
    if values.ndim + 1 == valid.ndim and valid.shape[1] == 1:
        values = values.unsqueeze(1)
    valid = torch.broadcast_to(valid, values.shape)
    # Sanitizing before downstream arithmetic is done by individual losses.
    return torch.where(valid, values, torch.zeros_like(values)).sum() / valid.sum().clamp_min(1)


def masked_residual(prediction, target, valid):
    mask = torch.broadcast_to(valid.bool(), prediction.shape)
    return torch.where(mask, prediction, torch.zeros_like(prediction)) - torch.where(mask, target, torch.zeros_like(target))


def robust_flow_loss(prediction, target, valid):
    error = torch.linalg.vector_norm(masked_residual(prediction, target, valid).float(), dim=1, keepdim=True)
    # Subtract epsilon: exact zero prediction has exact zero regression loss.
    return masked_mean(torch.sqrt(error.square() + 1e-4) - 0.01, valid), masked_mean(error, valid)


def local_variance_loss(prediction, target, log_variance, valid):
    residual2 = masked_residual(prediction, target, valid).float().square().sum(dim=1, keepdim=True).detach()
    log_variance = torch.where(valid.bool(), log_variance.float(), torch.zeros_like(log_variance.float()))
    return masked_mean(0.5 * (residual2 * torch.exp(-log_variance) + log_variance), valid)


def source_depth_loss(prediction, target):
    # Source depth remains supervised even when its target-frame correspondence
    # is occluded. Nonfinite/zero source depths never become regression targets.
    valid = torch.isfinite(target) & (target > 0)
    residual = masked_residual(prediction, target, valid).float()
    mse = masked_mean(residual.square(), valid)
    return mse / 2500.0, torch.sqrt(mse).detach(), valid


def graph_transport_smooth(displacements, predicted_rotation, scene_frame="source_camera"):
    if displacements.shape[1] < 2:
        return displacements.sum() * 0.0
    previous = displacements[:, :-1].float()
    if scene_frame == "source_camera":
        # Compare in C_(k+1). Do not rotate points/translations; these are vectors.
        # Detaching prevents this auxiliary regularizer from changing pose to
        # compensate for deformation. It never consumes a ground-truth pose.
        previous = torch.einsum("bpij,bpnj->bpni", predicted_rotation[:, :-1].float().detach(), previous)
    elif scene_frame != "world":
        raise ValueError("Unknown scene frame")
    return (previous - displacements[:, 1:].float()).square().mean()


def rotation_error_degrees(predicted, target):
    relative = predicted.float().transpose(-1, -2) @ target.float()
    sine_vector = torch.stack([relative[..., 2, 1] - relative[..., 1, 2],
                               relative[..., 0, 2] - relative[..., 2, 0],
                               relative[..., 1, 0] - relative[..., 0, 1]], dim=-1) * 0.5
    sine = torch.linalg.vector_norm(sine_vector, dim=-1)
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
    return torch.atan2(sine, cosine.clamp(-1, 1)) * (180.0 / torch.pi)


DEFAULT_WEIGHTS = {"observed": 1., "camera": 1., "tissue": 1., "scene": 1., "depth": 1.,
                   "layers": 1., "rotation": .1, "translation": .5, "visibility": .1,
                   "variance": .05, "anchor": .1, "graph_smooth": .01,
                   "seed_rotation": 0., "seed_translation": 0.}


def compute_losses(outputs, batch, scene_frame="source_camera", loss_weights=None):
    dense = {key: outputs[key].flatten(0, 1).float() for key in
             ["observed_flow", "depth", "layers", "log_variance", "visibility", "scene_flow", "camera_flow", "tissue_flow"]}
    valid = batch["visible"].flatten(0, 1).bool()
    depth_target = batch["depth_mm"].flatten(0, 1).float()
    depth_loss, depth_rmse, depth_valid = source_depth_loss(dense["depth"], depth_target)
    losses = {"depth": depth_loss}
    metrics = {"depth_rmse": depth_rmse}
    for name, target in [("observed", "observed_flow_gt"), ("camera", "camera_flow_gt"),
                         ("tissue", "tissue_flow_gt"), ("scene", "scene_flow_target")]:
        # Shared visibility domain keeps all flow comparisons like-for-like.
        # Source depth alone cannot certify positive target-camera z of a
        # camera-only projection, so it must not expand this flow mask.
        mask = valid
        losses[name], metric = robust_flow_loss(dense[name + "_flow"], batch[target].flatten(0, 1).float(), mask)
        metrics[name + "_epe"] = metric.detach()
    semantic = torch.cat([batch[key].flatten(0, 1) for key in ["static_anchor", "deforming", "instrument"]], dim=1)
    labels = semantic.long().argmax(dim=1)
    label_domain = semantic.any(dim=1, keepdim=True)
    losses["layers"] = masked_mean(F.cross_entropy(dense["layers"], labels, weight=dense["layers"].new_tensor([1., 20., 0.]), reduction="none"), valid & label_domain)
    losses["visibility"] = F.binary_cross_entropy_with_logits(dense["visibility"], valid.float())
    relative = batch["T_relative"].flatten(0, 1).float()
    losses["rotation"] = rotation_error_degrees(outputs["rotation"].flatten(0, 1), relative[:, :3, :3]).mean()
    losses["translation"] = torch.linalg.vector_norm(outputs["translation"].flatten(0, 1).float() - relative[:, :3, 3], dim=-1).mean()
    losses["seed_rotation"] = rotation_error_degrees(outputs["seed_rotation"].flatten(0, 1), relative[:, :3, :3]).mean()
    losses["seed_translation"] = torch.linalg.vector_norm(outputs["seed_translation"].flatten(0, 1).float() - relative[:, :3, 3], dim=-1).mean()
    losses["variance"] = local_variance_loss(dense["tissue_flow"], batch["tissue_flow_gt"].flatten(0, 1).float(), dense["log_variance"], valid)
    anchor_target = semantic[:, 0].float().sum(dim=(-1, -2)) / semantic.float().sum(dim=(1, 2, 3)).clamp_min(1)
    losses["anchor"] = F.binary_cross_entropy_with_logits(outputs["anchor_support"].flatten(0, 1).float(), anchor_target[:, None])
    losses["graph_smooth"] = graph_transport_smooth(outputs["graph_displacements"], outputs["rotation"], scene_frame)
    weights = dict(DEFAULT_WEIGHTS)
    if loss_weights:
        if set(loss_weights) - set(weights):
            raise ValueError("Unknown loss weight names")
        weights.update(loss_weights)
    total = sum(weights[key] * value for key, value in losses.items())
    return {"total": total, **losses, **metrics}
