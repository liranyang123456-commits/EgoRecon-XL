"""Fail-closed checkpoint adapter: RGB/K inference, explicit 3D semantics."""
import torch

from coordinate_geometry import coordinate_contract
from egorecon_xl_model import EgoReconXL


def load_corrected_checkpoint(path, device="cuda", expected_scene_frame="source_camera"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    expected = coordinate_contract(expected_scene_frame)
    if checkpoint.get("coordinate_contract") != expected:
        raise ValueError("Checkpoint 3D coordinate contract missing or differs from requested evaluation")
    model_config = dict(checkpoint["run"]["model"])
    if model_config.get("scene_frame") != expected_scene_frame:
        raise ValueError("Model config and checkpoint coordinate contract disagree")
    model_config["pretrained"] = False
    model = EgoReconXL(**model_config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    return model, checkpoint


@torch.inference_mode()
def predict_rgb(model, images, intrinsic, image_next=None):
    """RGB and per-pair K only. Ground truth may be used AFTER this for scoring."""
    if model.training:
        raise ValueError("Evaluation model must be in eval mode")
    return model(images, intrinsic, image_next=image_next)
