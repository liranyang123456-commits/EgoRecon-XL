# EgoRecon-XL & EgoDeform-Sim

Official code, counterfactual benchmark generators, SHA-256 protocol manifests, evaluation adapters, and reproducibility ledgers for:

> **How Endoscope Ego-Motion Governs Visual Tracking and Dynamic Scene Reconstruction: Foundation-Model Analysis and Decoupled Learning**  
> Ranyang Li*, Nan Wei, Zhipeng Lin, Xiaodong Guo, Wufeng Liu, and Chao Fan

---

## Overview

In monocular endoscopy, 6-DoF camera ego-motion governs both visual tracking and dynamic 3D/4D scene reconstruction, yet non-rigid soft-tissue deformation projects onto the same 2D optical-flow field. This repository provides the complete implementation and verification suite across all five stages of the study:

1. **`egodeform_sim/` — Counterfactual Digital-Twin Benchmark (`EgoDeform-Sim`)**: Deterministic Blender rendering, nine-mode physiological/mechanical soft-tissue deformation programs, paired camera-only / tissue-only / coupled twins across seen (`c1`) and unseen (`c2`) C3VDv2 regional meshes, and analytically verified stride-matched ($\Delta k = 16$, $0.533\,\mathrm{s}$) persistent 3D material-horizon and target-$z$-buffer visibility exporters.
2. **`egorecon_xl/` — Static-Anchor-Gated Decoupled Learning (`EgoRecon-XL`)**: Reflection-invariant source-camera motion formulation ($O(3)\ltimes\mathbb{R}^3$ gauge-invariant), Swin-B + factorized spatial-temporal attention encoder, pairwise 32-query 3D deformation graph with stop-gradient camera-frame transport, parameter-free FP32 damped Gauss-Newton $SE(3)$ pose solver, horizon-aligned multi-task losses, and exact deterministic DataLoader-replay resumption. Includes pre-audit / code-only reference implementations (`egorecon_xl/legacy_audit/`) for Stage I & Stage IV supervisory audits.
3. **`evaluation/` & `manifests/` — Unified $SO(3)$ Geodesic & Dense 3D Evaluation**: Fail-closed evaluators (`evaluate_pose_manifest.py`, `evaluate_corrected_unified.py`, `evaluate_new_dense.py`, `c3vd_eval_corrected.py`), real-endoscopy manifest builders (`C3VD`/`C3VDv2`, `StereoMIS` across $0.267\,\mathrm{s}$ / $0.533\,\mathrm{s}$ / $1.067\,\mathrm{s}$ cadences, `SCARED` 22 keyframes, and $\pm 10\%$ focal perturbations), multi-seed/12-factor ablation runners (`run_major3_ablations_v3.py`), and frozen SHA-256 manifests for all eight protocols.
4. **`baselines/` — External Visual Tracker Adapters**: Unified evaluation wrappers under identical RGB frame hashes, nine-frame sliding windows, and $SO(3)$ SVD projection for `VGGT-1B`, `VGGT-Omega`, `StreamVGGT`, `Reloc3r-512`, `MonST3R`, `Endo-FASt3r`, `Endo3R`, and `DVGT-1`.
5. **`downstream/` — Dynamic Scene Reconstruction Coupling (`L1`–`L3`)**: Pose-substitution and soft scene-flow coupling utilities for `3DGS` and `SimCol3D S1` (`Endo-4DGX`), alongside exported relative camera trajectories (`downstream/trajectories/*.npz`).
6. **`results/`, `reproduce/`, & `tests/` — Frozen Result Ledgers, Table/Figure Builders, and Unit Tests**: Complete result archives and automated unit tests verifying coordinate closure, left-$SE(3)$ solver Jacobians, target-$z$-buffer visibility, and loss reductions.

---

## Installation & Quick Verification

```bash
pip install -r requirements.txt
pytest tests/ -q
```

`pytest tests/` verifies $O(3)$ reflection closure, source-camera 3D target invariance, target-$z$-buffer visibility masks, $SO(3)$ geodesic scoring, and `EgoRecon-XL` forward/loss contracts without requiring external datasets.

---

## Reproducing Core Workflows

### 1. Generate Stride-Matched ($\Delta k = 16$) Counterfactual Pairs (`EgoDeform-Sim`)
Public source colonic surface meshes are obtained from [C3VDv2](https://doi.org/10.1038/s41597-026-07471-1) (CC BY 4.0; asset hashes in `manifests/official_mesh_download_manifest.json`).

```bash
# Export horizon-verified (k -> k+16) RGB/depth/flow/3D material pairs with target z-buffer visibility
python egodeform_sim/prepare_training_pairs_v2.py <rendered_sequence_root> --output ./training_pairs --stride 16
```

### 2. Train `EgoRecon-XL` & Single-Factor Ablations
```bash
# Primary source-camera horizon-aligned training (saves 1,000-update and 5,000-update checkpoints)
python egorecon_xl/train_corrected_xl.py \
  --config egorecon_xl/configs/source_camera_5000.json \
  --data ./training_pairs \
  --manifest ./training_native_manifest.json \
  --warmstart ./checkpoints_archive/BEST_v2data_step100000.pt \
  --output ./runs/egorecon_xl_source_cam

# Equal-budget world-coordinate control (EgoRecon-XL World-1k)
python egorecon_xl/train_corrected_xl.py \
  --config egorecon_xl/configs/world_control_1000.json \
  --data ./training_pairs \
  --manifest ./training_native_manifest.json \
  --warmstart ./checkpoints_archive/BEST_v2data_step100000.pt \
  --output ./runs/egorecon_xl_world_1k
```

### 3. Evaluate on Synthetic & Real Endoscopic Manifests
```bash
# Evaluate EgoRecon-XL (1k) on any frozen SHA-256 benchmark manifest (Original-100, Cross-Region-40, C3VD, StereoMIS, SCARED)
python evaluation/c3vd_eval_corrected.py \
  --manifest manifests/c3vd_pose_manifest.json \
  --validation-code evaluation \
  --implementation-dir egorecon_xl \
  --checkpoint ./checkpoints_archive/checkpoint_update001000.pt \
  --expected-checkpoint-sha256 822ec6a3d5c80b649c0077ca001f74df7313fd6468eb211a91ba5624e838eb07 \
  --scene-frame source_camera \
  --output ./eval_out/c3vd_egorecon_xl_1k
```

### 4. Regenerate Summary Tables & Figures from Verified Ledgers
All aggregate and per-sequence evaluation records are archived in `results/` (`master_results_summary.json`, `experiment_results_20261124.json`, `original_100_native_comparison.json`, `results/dvgt1/`), with deterministic table and figure builders in `reproduce/`.

---

## Checkpoints & Third-Party Datasets

Full checkpoint provenance and SHA-256 digests are recorded in `manifests/CHECKPOINTS_SHA256.json`:
- **`EgoRecon-XL (1k)`** (`checkpoint_update001000.pt`, 215.5M parameters): SHA-256 prefix `822ec6a3d5c80b64`
- **`Pre-audit XL (100k)`** (`BEST_v2data_step100000.pt`, warm-start & pre-audit collapse baseline): SHA-256 prefix `de025bdcc85e4eab`

Because individual `.pt` checkpoints (weights + AdamW moments, ~2.59 GB each) exceed standard Git file limits, check the repository Releases page for weight archives or verify locally trained checkpoints against `manifests/CHECKPOINTS_SHA256.json`.

Third-party real and synthetic benchmarks are publicly available from their original authors under their respective licenses:
- **C3VD / C3VDv2**: [https://durrlab.github.io/C3VD/](https://durrlab.github.io/C3VD/)
- **StereoMIS**: [https://doi.org/10.1007/s11548-023-02919-w](https://doi.org/10.1007/s11548-023-02919-w)
- **SCARED**: [https://endovissub2019-scared.grand-challenge.org/](https://endovissub2019-scared.grand-challenge.org/)
- **SimCol3D**: [https://www.ucl.ac.uk/interventional-surgical-sciences/simcol3d-data](https://www.ucl.ac.uk/interventional-surgical-sciences/simcol3d-data)

## License

Code and scripts in this repository are released under the [MIT License](LICENSE).
