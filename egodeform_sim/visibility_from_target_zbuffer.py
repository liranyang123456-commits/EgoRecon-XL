"""Forward material visibility against the *target raster's* camera-z buffer.

This module has no renderer, Torch, EXR, OpenCV or SciPy dependency. The target
depth array must be camera-axis z (not Euclidean range), in the same units as
material_depth. It must be indexed by TARGET image pixels, not source material
indices. Invalid coordinates are rejected rather than clipped into the image.
"""
from __future__ import annotations

import numpy as np

CACHE_VERSION = "target-raster-zbuffer-horizon-v2"


def audit_raster_pixel_centers(projected_pixels, valid, *, median_tolerance=0.08, p99_tolerance=0.55):
    """Infer 0 or 0.5 pixel-centre offset from rendered Position projections.

    Blender's edge-origin image coordinates commonly put pixel centres at
    index+0.5. The z-buffer helper uses integer-centred raster indices. Detect
    and record this offset rather than shifting fields or guessing from K.
    """
    uv = np.asarray(projected_pixels, dtype=float)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(uv).all(axis=-1)
    if uv.ndim != 3 or uv.shape[-1] != 2 or mask.shape != uv.shape[:2] or not mask.any():
        raise ValueError('No valid HxW rendered Position projections for pixel-centre audit')
    yy, xx = np.indices(mask.shape)
    delta = (uv - np.stack([xx, yy], axis=-1))[mask]
    median = np.median(delta, axis=0)
    offset = np.array([min((0., .5), key=lambda v: abs(v - m)) for m in median])
    p99 = np.percentile(np.abs(delta - offset), 99, axis=0)
    if np.any(np.abs(median - offset) > median_tolerance) or np.any(p99 > p99_tolerance):
        raise ValueError(f'Projection/target-raster convention mismatch: median={median}, p99={p99}')
    return {'offset_uv': offset.tolist(), 'median_projection_minus_index_uv': median.tolist(),
            'p99_abs_residual_uv': p99.tolist(), 'valid_pixels': int(mask.sum())}


def visibility_from_target_zbuffer(
    projected_pixels,
    material_depth,
    source_valid,
    target_depth,
    target_valid,
    *,
    absolute_tolerance_mm=0.5,
    relative_tolerance=0.01,
):
    """Return one Boolean visibility value per source material point.

    ``projected_pixels[..., (u, v)]`` and ``material_depth`` describe the source
    material point at the following time in the TARGET camera. ``target_depth``
    and ``target_valid`` describe visible surface samples on the TARGET raster.
    Source validity must already include source-world/projection validity.

    Sampling uses NumPy rint (ties to even), preserving the cached exporter's
    nearest-pixel rule. Both continuous [0, width) x [0, height) bounds and the
    rounded integer bounds are checked. A coordinate whose rounded index leaves
    the image is rejected, never clipped to its edge. Depths must be finite and
    strictly positive. Agreement uses the existing strict threshold
    abs(z - z_buffer) < max(absolute_tolerance_mm, relative_tolerance * z).
    """
    uv = np.asarray(projected_pixels, dtype=np.float64)
    z = np.asarray(material_depth, dtype=np.float64)
    source = np.asarray(source_valid)
    target = np.asarray(target_depth, dtype=np.float64)
    target_mask = np.asarray(target_valid)
    if uv.ndim < 2 or uv.shape[-1] != 2:
        raise ValueError("projected_pixels must have shape (..., 2)")
    if z.shape != uv.shape[:-1] or source.shape != z.shape:
        raise ValueError("material_depth and source_valid must match source coordinates")
    if target.ndim != 2 or min(target.shape) < 1 or target_mask.shape != target.shape:
        raise ValueError("target_depth and target_valid must have the same nonempty HxW shape")
    if source.dtype.kind != "b" or target_mask.dtype.kind != "b":
        raise TypeError("source_valid and target_valid must be Boolean masks")
    atol = float(absolute_tolerance_mm)
    rtol = float(relative_tolerance)
    if not np.isfinite([atol, rtol]).all() or atol < 0 or rtol < 0:
        raise ValueError("depth tolerances must be finite and nonnegative")

    height, width = target.shape
    finite = np.isfinite(uv).all(axis=-1) & np.isfinite(z)
    candidate = (source & finite & (z > 0)
                 & (uv[..., 0] >= 0) & (uv[..., 0] < width)
                 & (uv[..., 1] >= 0) & (uv[..., 1] < height))
    # Cast only finite, bounded coordinates: NaN/Inf/huge inputs never become
    # integer indices or generate invalid-cast warnings.
    x = np.zeros(z.shape, dtype=np.int64)
    y = np.zeros(z.shape, dtype=np.int64)
    x[candidate] = np.rint(uv[..., 0][candidate]).astype(np.int64)
    y[candidate] = np.rint(uv[..., 1][candidate]).astype(np.int64)
    candidate &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
    result = np.zeros(z.shape, dtype=bool)
    if not candidate.any():
        return result
    sampled_depth = target[y[candidate], x[candidate]]
    sampled_valid = target_mask[y[candidate], x[candidate]]
    good_target = sampled_valid & np.isfinite(sampled_depth) & (sampled_depth > 0)
    values = np.zeros(sampled_depth.shape, dtype=bool)
    # Avoid invalid subtraction even when the target buffer contains NaN/Inf.
    depths = z[candidate][good_target]
    values[good_target] = (np.abs(depths - sampled_depth[good_target])
                          < np.maximum(atol, rtol * depths))
    result[candidate] = values
    return result
