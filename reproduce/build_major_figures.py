#!/usr/bin/env python3
"""Generate publication 3-panel summary figure major_revisions_summary.pdf from verified JSON artifacts."""
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parent
FLAT = ROOT / "major_revisions_20261124" / "flat"
M100_PATH = ROOT.parent / "mia-validation-20261121" / "validation" / "full_native_external_manifest.json"
CLOUD_EVAL = ROOT.parents[2] / "cloud-results" / "20261122-corrected" / "corrected_20261121" / "corrected_evaluation"

sys.path.insert(0, str(ROOT))
from build_final_tables import compute_new40_metrics


def load(path_or_name):
    p = Path(path_or_name)
    if not p.is_absolute():
        p = FLAT / p
    return json.loads(p.read_text(encoding="utf-8"))


def dense_mean(path, metric):
    seqs = load(path)["sequences"]
    vals = [s["metrics"][metric]["value"] for s in seqs.values() if s["metrics"][metric]["value"] is not None]
    return st.mean(vals)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    c3 = load("c3vd_major1_summary.json")
    sm = load("stereomis_major1_summary.json")
    sc = load("scared_allkf_major1_summary.json")

    fig = plt.figure(figsize=(14.6, 5.0))
    outer = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[0.96, 1.48, 0.92], wspace=0.25)

    # ------------------------------------------------------------------
    # Panel A: Real-Endoscopy Generalization vs Static False Leakage
    # ------------------------------------------------------------------
    axA = fig.add_subplot(outer[0])
    methods_A = [
        ("Pre-audit 100k", "xl_original_100k"),
        ("EgoRecon-XL (1k)", "xl_source_cam_1000"),
        ("EgoRecon-XL (5k)", "xl_source_cam_5000"),
        ("NoSolver", "xl_source_cam_1000_nosolver"),
        ("DVGT-1", "dvgt1"),
        ("Reloc3r", "reloc3r"),
        ("StreamVGGT", "streamvggt"),
        ("VGGT-1B", "vggt"),
        ("Endo3R", "endo3r"),
    ]
    y = np.arange(len(methods_A))
    c3_vals = [c3["methods"][k]["rpe_r"] for _, k in methods_A]
    sm_stat = [sm["methods"][k]["rpe_r_static"] for _, k in methods_A]
    sc_vals = [sc["methods"][k]["rpe_r"] for _, k in methods_A]

    axA.axvline(c3["zero_motion_rpe_r"], color="#1b9e77", ls="--", lw=1.0, alpha=0.8, label="Zero ref. C3VD (0.27)")
    axA.axvline(sc["zero_motion_rpe_r"], color="#7570b3", ls=":", lw=1.0, alpha=0.8, label="Zero ref. SCARED (0.81)")
    axA.axvline(sm["zero_motion_rpe_r_static"], color="#d95f02", ls="-.", lw=0.9, alpha=0.7, label="Zero ref. SM stat. (0.005)")

    axA.scatter(c3_vals, y + 0.16, marker="o", s=38, color="#1b9e77", edgecolor="white", linewidth=0.5, zorder=4, label="C3VD RPE-r (6 clips)")
    axA.scatter(sm_stat, y, marker="s", s=34, color="#d95f02", edgecolor="white", linewidth=0.5, zorder=4, label="StereoMIS static (25 clips)")
    axA.scatter(sc_vals, y - 0.16, marker="^", s=40, color="#7570b3", edgecolor="white", linewidth=0.5, zorder=4, label="SCARED RPE-r (88 clips)")
    for yi, cv, sv, scv in zip(y, c3_vals, sm_stat, sc_vals):
        xs = [v for v in (cv, sv, scv) if not np.isnan(v)]
        axA.plot([min(xs), max(xs)], [yi, yi], color="#cccccc", lw=0.9, zorder=1)

    axA.set_xscale("log")
    axA.set_xlim(0.003, 28.0)
    axA.set_yticks(y)
    axA.set_yticklabels([m[0] for m in methods_A])
    axA.invert_yaxis()
    axA.set_xlabel(r"Mean rotation error RPE-r ($^\circ$, log scale)")
    axA.set_title("(A) Real endoscopy: domain gap vs. static leakage", fontweight="bold", pad=8)
    axA.grid(axis="x", which="major", ls=":", alpha=0.35)
    axA.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=True, framealpha=0.95, fontsize=6.4, handletextpad=0.3, borderpad=0.35, labelspacing=0.25)

    # ------------------------------------------------------------------
    # Panel B: Major 3 Corrected-Cache Isolation & Multi-Seed Curve
    # ------------------------------------------------------------------
    gsB = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.22)
    bx1 = fig.add_subplot(gsB[0])
    bx2 = fig.add_subplot(gsB[1], sharex=bx1)
    bx3 = fig.add_subplot(gsB[2], sharex=bx1)

    seed_arms = [
        ("s1", CLOUD_EVAL / "source1000_new40_dense_pose/results.json", CLOUD_EVAL / "source1000_new40_dense_pose/dense_results.json"),
        ("s2", FLAT / "source1000_seed2_new40_dense_pose_results.json", FLAT / "source1000_seed2_new40_dense_pose_dense_results.json"),
        ("s3", FLAT / "source1000_seed3_new40_dense_pose_results.json", FLAT / "source1000_seed3_new40_dense_pose_dense_results.json"),
        ("s4", FLAT / "source1000_seed4_new40_dense_pose_results.json", FLAT / "source1000_seed4_new40_dense_pose_dense_results.json"),
        ("s5", FLAT / "source1000_seed5_new40_dense_pose_results.json", FLAT / "source1000_seed5_new40_dense_pose_dense_results.json"),
    ]
    s_mag = [compute_new40_metrics(p)["mag_pct"] for _, p, _ in seed_arms]
    s_disp = [dense_mean(d, "scene_magnitude_mm") for _, _, d in seed_arms]
    s_dep = [dense_mean(d, "depth_source_valid_rmse_mm") for _, _, d in seed_arms]

    c2k_arms = ["source1000_curve_s1_u2000", "source1000_curve_s2_u2000"]
    c2_mag = [compute_new40_metrics(FLAT / f"{a}_new40_dense_pose_results.json")["mag_pct"] for a in c2k_arms]
    c2_disp = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "scene_magnitude_mm") for a in c2k_arms]
    c2_dep = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "depth_source_valid_rmse_mm") for a in c2k_arms]

    c3k_arms = ["source1000_curve_s1_u3000", "source1000_curve_s2_u3000"]
    c3_mag = [compute_new40_metrics(FLAT / f"{a}_new40_dense_pose_results.json")["mag_pct"] for a in c3k_arms]
    c3_disp = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "scene_magnitude_mm") for a in c3k_arms]
    c3_dep = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "depth_source_valid_rmse_mm") for a in c3k_arms]

    c5k_arms = ["source1000_curve_s1_u5000", "source1000_curve_s2_u5000"]
    c5_mag = [compute_new40_metrics(FLAT / f"{a}_new40_dense_pose_results.json")["mag_pct"] for a in c5k_arms]
    c5_disp = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "scene_magnitude_mm") for a in c5k_arms]
    c5_dep = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "depth_source_valid_rmse_mm") for a in c5k_arms]

    c75_arms = ["source1000_curve_s1_u7500", "source1000_curve_s2_u7500"]
    c75_mag = [compute_new40_metrics(FLAT / f"{a}_new40_dense_pose_results.json")["mag_pct"] for a in c75_arms]
    c75_disp = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "scene_magnitude_mm") for a in c75_arms]
    c75_dep = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "depth_source_valid_rmse_mm") for a in c75_arms]

    c10_arms = ["source1000_curve_s1_u10000", "source1000_curve_s2_u10000"]
    c10_mag = [compute_new40_metrics(FLAT / f"{a}_new40_dense_pose_results.json")["mag_pct"] for a in c10_arms]
    c10_disp = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "scene_magnitude_mm") for a in c10_arms]
    c10_dep = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "depth_source_valid_rmse_mm") for a in c10_arms]

    labels_B = ["Seed 1–5", "NoCam", "NoSolv†", "Solv-1", "NoGrp", "NoTis†", "NoObs", "NoVar", "NoAnc", "NoScn", "NoDep", "NoLay†", "NoVis", "Cur 2k", "Cur 3k", "Cur 5k", "Cur 7.5k", "Cur 10k"]
    mags_B = [st.mean(s_mag)]
    mags_err = [st.stdev(s_mag)]
    disps_B = [st.mean(s_disp)]
    disps_err = [st.stdev(s_disp)]
    deps_B = [st.mean(s_dep)]
    deps_err = [st.stdev(s_dep)]

    abl_groups = [
        ["source1000_nocamera"],
        ["source1000_nosolver", "source1000_nosolver_s2"],
        ["source1000_solver1"],
        ["source1000_nograph"],
        ["source1000_notissue", "source1000_notissue_s2"],
        ["source1000_noobserved"],
        ["source1000_novariance"],
        ["source1000_noanchor"],
        ["source1000_noscene"],
        ["source1000_nodepth"],
        ["source1000_nolayers", "source1000_nolayers_s2", "source1000_nolayers_s3"],
        ["source1000_novisibility"],
    ]
    for grp in abl_groups:
        gm = [compute_new40_metrics(FLAT / f"{a}_new40_dense_pose_results.json")["mag_pct"] for a in grp]
        gd = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "scene_magnitude_mm") for a in grp]
        gp = [dense_mean(FLAT / f"{a}_new40_dense_pose_dense_results.json", "depth_source_valid_rmse_mm") for a in grp]
        mags_B.append(st.mean(gm))
        mags_err.append(st.stdev(gm) if len(gm) > 1 else 0.0)
        disps_B.append(st.mean(gd))
        disps_err.append(st.stdev(gd) if len(gd) > 1 else 0.0)
        deps_B.append(st.mean(gp))
        deps_err.append(st.stdev(gp) if len(gp) > 1 else 0.0)

    mags_B += [st.mean(c2_mag), st.mean(c3_mag), st.mean(c5_mag), st.mean(c75_mag), st.mean(c10_mag)]
    mags_err += [st.stdev(c2_mag), st.stdev(c3_mag), st.stdev(c5_mag), st.stdev(c75_mag), st.stdev(c10_mag)]
    disps_B += [st.mean(c2_disp), st.mean(c3_disp), st.mean(c5_disp), st.mean(c75_disp), st.mean(c10_disp)]
    disps_err += [st.stdev(c2_disp), st.stdev(c3_disp), st.stdev(c5_disp), st.stdev(c75_disp), st.stdev(c10_disp)]
    deps_B += [st.mean(c2_dep), st.mean(c3_dep), st.mean(c5_dep), st.mean(c75_dep), st.mean(c10_dep)]
    deps_err += [st.stdev(c2_dep), st.stdev(c3_dep), st.stdev(c5_dep), st.stdev(c75_dep), st.stdev(c10_dep)]

    xb = np.arange(len(labels_B))
    colors_B = ["#2b5c8f", "#c51b7d", "#d62728", "#ef8a62", "#6c8ebf", "#6c8ebf", "#6c8ebf", "#6c8ebf", "#6c8ebf", "#ff7f0e", "#9467bd", "#6c8ebf", "#6c8ebf", "#66c2a5", "#1b9e77", "#0f766e", "#115e59", "#134e4a"]

    bx1.bar(xb, mags_B, yerr=mags_err, color=colors_B, capsize=2.0, width=0.68, error_kw={"lw": 0.85})
    bx1.set_ylabel("CR-40\nMag (%)")
    bx1.set_ylim(0, 72)
    bx1.set_title("(B) Module ablations & training schedule (CR-40)", fontweight="bold", pad=8)
    for i, v in enumerate(mags_B):
        bx1.text(i, v + mags_err[i] + 1.6, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=5.8)

    bx2.bar(xb, disps_B, yerr=disps_err, color=colors_B, capsize=2.0, width=0.68, error_kw={"lw": 0.85})
    bx2.set_ylabel("3D $|s|_2$\n(mm)")
    bx2.set_ylim(0, 1.08)
    for i, v in enumerate(disps_B):
        bx2.text(i, v + disps_err[i] + 0.03, f"{v:.2f}" if v > 0 else "0.00", ha="center", va="bottom", fontsize=5.6)

    bx3.bar(xb, deps_B, yerr=deps_err, color=colors_B, capsize=2.0, width=0.68, error_kw={"lw": 0.85})
    bx3.axhline(45.76, color="#666666", ls="--", lw=0.8, label="Zero ref. (45.8)")
    bx3.set_ylabel("Depth\n(mm)")
    bx3.set_ylim(0, 76)
    for i, v in enumerate(deps_B):
        bx3.text(i, v + deps_err[i] + 1.9, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6)
    bx3.set_xticks(xb)
    bx3.set_xticklabels(labels_B, rotation=32, ha="right", rotation_mode="anchor", fontsize=6.4)
    bx3.legend(loc="upper left", frameon=False, fontsize=6.5)
    plt.setp(bx1.get_xticklabels(), visible=False)
    plt.setp(bx2.get_xticklabels(), visible=False)

    # ------------------------------------------------------------------
    # Panel C: Major 4 Downstream Closure (3DGS + SimCol3D Endo-4DGX)
    # ------------------------------------------------------------------
    gsC = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2], hspace=0.45)
    cx1 = fig.add_subplot(gsC[0])
    cx2 = fig.add_subplot(gsC[1])

    g4 = load("major4_3dgs_results.json")
    seqs_3d = [
        ("Stop-go", "camera_05_rcm_stop_and_go__camera_only", 17.14),
        ("Push 8mm", "core_local_push_mixed_8.0mm__both", 25.16),
        ("Perist. 2mm", "core_peristalsis_lateral_2.0mm__both", 17.29),
    ]
    xc = np.arange(len(seqs_3d))
    w = 0.19
    gt_p = [g4[f"{k}__gtpose"]["PSNR"] for _, k, _ in seqs_3d]
    ar_p = [a for _, _, a in seqs_3d]
    s1_p = [g4[f"{k}__src1000"]["PSNR"] for _, k, _ in seqs_3d]
    s5_p = [g4[f"{k}__src5000"]["PSNR"] for _, k, _ in seqs_3d]

    cx1.bar(xc - 1.5 * w, gt_p, w, color="#4d4d4d", label="GT")
    cx1.bar(xc - 0.5 * w, ar_p, w, color="#b2abd2", label="Pre-audit 61k")
    cx1.bar(xc + 0.5 * w, s1_p, w, color="#2b83ba", label="XL (1k)")
    cx1.bar(xc + 1.5 * w, s5_p, w, color="#1b9e77", label="XL (5k)")
    cx1.set_xticks(xc)
    cx1.set_xticklabels([s[0] for s in seqs_3d], fontsize=7.2)
    cx1.set_ylabel("PSNR (dB)")
    cx1.set_ylim(0, 49)
    cx1.set_title("(C) Downstream 3DGS & SimCol3D closure", fontweight="bold", pad=8)
    cx1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9, fontsize=6.4, handletextpad=0.3, columnspacing=0.6)

    s4 = load("major4_simcol_4dgx_results.json")
    sc_arms = [
        ("Base", 11.40, 14.62),
        ("61k\nL1", 12.28, 15.10),
        ("61k\nL2", 12.63, 14.99),
        ("XL-1k\nL1", s4["public_baselines/endo4dgx_simcol_src1000_l1/test/ours_7000/renders"]["PSNR"], s4["public_baselines/endo4dgx_simcol_src1000_l1/test/ours_7000/render_restored"]["PSNR"]),
        ("XL-1k\nL2", s4["public_baselines/endo4dgx_simcol_src1000_l2/test/ours_7000/renders"]["PSNR"], s4["public_baselines/endo4dgx_simcol_src1000_l2/test/ours_7000/render_restored"]["PSNR"]),
        ("XL-5k\nL1", s4["public_baselines/endo4dgx_simcol_src5000_l1/test/ours_7000/renders"]["PSNR"], s4["public_baselines/endo4dgx_simcol_src5000_l1/test/ours_7000/render_restored"]["PSNR"]),
    ]
    xs2 = np.arange(len(sc_arms))
    w2 = 0.35
    cx2.bar(xs2 - w2 / 2, [x[1] for x in sc_arms], w2, color="#80b1d3", label="Raw")
    cx2.bar(xs2 + w2 / 2, [x[2] for x in sc_arms], w2, color="#fb8072", label="Restored")
    for i, (_, r_v, s_v) in enumerate(sc_arms):
        cx2.text(i + w2 / 2, s_v + 0.25, f"{s_v:.2f}", ha="center", va="bottom", fontsize=6.2)
    cx2.set_xticks(xs2)
    cx2.set_xticklabels([x[0] for x in sc_arms], fontsize=6.9)
    cx2.set_ylabel("SimCol PSNR")
    cx2.set_ylim(9, 18.8)
    cx2.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.6)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.12)
    out_pdf = ROOT / "major_revisions_summary.pdf"
    fig.savefig(out_pdf, dpi=300)
    print("Saved", out_pdf)


if __name__ == "__main__":
    main()
