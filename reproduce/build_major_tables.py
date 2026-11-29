#!/usr/bin/env python3
"""Generate verified LaTeX tables for MIA Major Revisions (Major 1, 3, 4) and update Protocol table."""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLAT = ROOT / "major_revisions_20261124" / "flat"
GEN = ROOT / "tables_final"
GEN.mkdir(exist_ok=True)

M100_PATH = ROOT.parent / "mia-validation-20261121" / "validation" / "full_native_external_manifest.json"
CLOUD_EVAL = ROOT.parents[2] / "cloud-results" / "20261122-corrected" / "corrected_20261121" / "corrected_evaluation"

sys.path.insert(0, str(ROOT))
from build_final_tables import compute_native100_metrics, compute_new40_metrics


def load(path_or_name):
    p = Path(path_or_name)
    if not p.is_absolute():
        p = FLAT / p
    return json.loads(p.read_text(encoding="utf-8"))


def scared_stats(entry, is_xl=True):
    ps = entry["per_sequence"]
    gt_sum = sum(s["gt_mag_deg"] for s in ps.values())
    pr_sum = sum(s["pred_mag_deg"] for s in ps.values())
    rpe = entry["mean"]["rpe_r_deg"] if is_xl else entry["mean_rpe_r_deg"]
    return rpe, 100.0 * pr_sum / gt_sum


def dense_stats(path):
    d = load(path)["sequences"]

    def m(k):
        vals = [s["metrics"][k]["value"] for s in d.values() if s["metrics"][k]["value"] is not None]
        return st.mean(vals) if vals else None

    return {
        "obs": m("observed_flow_epe_px"),
        "tis": m("physical_tissue_flow_epe_px"),
        "mae": m("scene_magnitude_mae_mm"),
        "mean": m("scene_magnitude_mm"),
        "dir": m("scene_direction_error_degrees"),
        "dep": m("depth_source_valid_rmse_mm"),
    }


def build_tab_protocols():
    tex = r"""\begin{table*}[!tbp]
\footnotesize
\setlength{\tabcolsep}{1.5pt}
\renewcommand{\arraystretch}{1.08}
\caption{Summary of evaluation benchmarks, exact dataset splits, sampling parameters, and diagnostic objectives. All synthetic clips and rectified real endoscopic clips are evaluated at $320\times256$ resolution (SimCol3D S1 at native $475\times475$) using SHA-256-verified frame manifests.}
\label{tab:protocols}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllll@{}}
\toprule
Benchmark & Scope (Seqs / Pairs) & Sampling \& Context & Ground-Truth Reference & Primary Evaluation Objective \\
\midrule
Original-100 & 100 / 6{,}300 (\texttt{c2\_cecum}) & Stride-16, 30\,Hz (33.6\,s), 9-fr. & Exact 6-DoF pose ($3.6{\times}10^{-15}$) & Native tracking \& leakage (Sec.~\ref{sec:mainbench}) \\
Cross-Region-40 & 40 / 640 (\texttt{c2} desc./sigm.) & Stride-16, 30\,Hz (8.53\,s), 9-fr. & Pose + 16-fr.\ 3D flow + depth & Unseen transfer \& 3D flow (Sec.~\ref{sec:mainbench}) \\
Matched-13 & 3 held-out / 13 total & 24 fr.\ (32/64-fr.\ gaps, 299 pairs) & Pose + $\mathrm{Sim}(3)$ ATE & 10-method SfM/VO/4D check (Sec.~\ref{sec:mainbench}) \\
C3VD / C3VDv2 & 6 / 144 (c1, c2, mold) & 25 uniform frames, 9-fr.\ win. & Optical pose + \texttt{cecum\_t1\_a} depth & Physical colon optics (Sec.~\ref{sec:realendo}) \\
StereoMIS & 87 / 2{,}088 (P1, P2\_0--8, P3) & Stride-16/32/64, 60\,Hz, 9-fr. & Stereo/kinematic camera pose & Surgical leakage vs.\ cadence (Sec.~\ref{sec:realendo}) \\
SCARED & 88 / 2{,}112 (ds.\ 1--3, 5--7) & Stride-4 (25 fr.\ $\times$ 22 kf.), 9-fr. & Dataset pose + kf.\ depth & Wide-baseline laparoscopy (Sec.~\ref{sec:realendo}) \\
Sparse-24 Audit & 100 / 2{,}300 (\texttt{c2\_cecum}) & 24 fr.\ (32/64-fr.\ gaps), 9-fr. & Pose + $\mathrm{Sim}(3)$ ATE & Cadence \& solver isolation (Sec.~\ref{sec:ablation}) \\
SimCol3D S1 & 1 / 7 test (43 train) & 50 fr.\ ($475{\times}475$), \texttt{438ee6} & Held-out RGB PSNR / SSIM & Downstream 4DGS transfer (Sec.~\ref{sec:recon}) \\
\bottomrule
\end{tabular*}
\end{table*}
"""
    (GEN / "tab_protocols.tex").write_text(tex, encoding="utf-8")


def build_tab_real_endoscopy():
    c3 = load("c3vd_major1_summary.json")
    c3_orig = load("major1_c3vd_dvgt_orig_results.json")["Original_100k"]
    sm = load("stereomis_major1_summary.json")
    sc = load("scared_allkf_major1_summary.json")

    def c3_row(key):
        if key == "Identity":
            return c3["zero_motion_rpe_r"], 0.0, None
        d = c3["methods"][key]
        dep = d.get("depth_cecum_t1_a")
        dval = dep["rmse_mm"] if isinstance(dep, dict) else None
        if key == "xl_original_100k" and dval is None:
            dval = c3_orig["depth"]["cecum_t1_a"]["rmse_mm_raw"]
        return d["rpe_r"], d["mag_ratio_pct"], dval

    def sm_row(key):
        if key == "Identity":
            return sm["zero_motion_rpe_r"], sm["zero_motion_rpe_r_moving"], sm["zero_motion_rpe_r_static"], 0.0
        d = sm["methods"][key]
        return d["rpe_r"], d["rpe_r_moving"], d["rpe_r_static"], d["mag_ratio_pct"]

    def sc_row(key):
        if key == "Identity":
            return sc["zero_motion_rpe_r"], 0.0
        d = sc["methods"][key]
        return d["rpe_r"], d["mag_ratio_pct"]

    rows_spec = [
        ("Identity (zero motion)", "Identity"),
        (r"\midrule\n\multicolumn{10}{@{}l}{\textit{EgoRecon-XL (legacy \& corrected-data checkpoints)}}\\", None),
        ("Original (100k)", "xl_original_100k"),
        ("Control (1000u)", "xl_control_1000"),
        ("Repaired (1000u)", "xl_repaired_1000"),
        ("Source-cam 1000", "xl_source_cam_1000"),
        ("Source-cam 5000", "xl_source_cam_5000"),
        ("World 1000", "xl_world_1000"),
        ("Source-cam 1000 (NoSolver)", "xl_source_cam_1000_nosolver"),
        (r"\midrule\n\multicolumn{10}{@{}l}{\textit{Pretrained external baselines (shared 9-frame / pairwise manifest)}}\\", None),
        ("DVGT-1", "dvgt1"),
        ("Endo3R", "endo3r"),
        ("Reloc3r-512", "reloc3r"),
        ("StreamVGGT", "streamvggt"),
        ("VGGT-1B", "vggt"),
    ]

    # Precompute learned bests (excluding Identity and NoSolver ablation row)
    learned_keys = [
        "xl_original_100k", "xl_control_1000", "xl_repaired_1000",
        "xl_source_cam_1000", "xl_source_cam_5000", "xl_world_1000",
        "dvgt1", "endo3r", "reloc3r", "streamvggt", "vggt",
    ]
    best_c3_rpe = min(c3_row(k)[0] for k in learned_keys)
    best_c3_dep = min(c3_row(k)[2] for k in learned_keys if c3_row(k)[2] is not None)
    best_sm_all = min(sm_row(k)[0] for k in learned_keys)
    best_sm_mov = min(sm_row(k)[1] for k in learned_keys)
    best_sm_stat = min(sm_row(k)[2] for k in learned_keys)
    best_sc_rpe = min(sc_row(k)[0] for k in learned_keys)

    def fmt(val, dec, is_best, is_learned):
        s = f"{val:.{dec}f}"
        return f"\\textbf{{{s}}}" if (is_learned and is_best) else s

    body = []
    for label, key in rows_spec:
        if key is None:
            body.append(label.replace(r"\n", "\n"))
            continue
        is_learned = key in learned_keys
        cr, cm, cd = c3_row(key)
        sa, smo, sst, sma = sm_row(key)
        sr, smag = sc_row(key)
        cr_s = fmt(cr, 4, abs(cr - best_c3_rpe) < 1e-6, is_learned)
        cd_s = fmt(cd, 2, cd is not None and abs(cd - best_c3_dep) < 1e-6, is_learned) if cd is not None else "--"
        sa_s = fmt(sa, 4, abs(sa - best_sm_all) < 1e-6, is_learned)
        smo_s = fmt(smo, 4, abs(smo - best_sm_mov) < 1e-6, is_learned)
        sst_s = fmt(sst, 4, abs(sst - best_sm_stat) < 1e-6, is_learned)
        sr_s = fmt(sr, 4, abs(sr - best_sc_rpe) < 1e-6, is_learned)
        smag_s = f"{smag:.1f}"
        body.append(f"{label} & {cr_s} & {cm:.1f} & {cd_s} & {sa_s} & {smo_s} & {sst_s} & {sma:.1f} & {sr_s} & {smag_s} \\\\")

    lines = [
        r"\begin{table*}[!tbp]",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\caption{Zero-shot real-endoscopy evaluation across C3VD (6 phantom colonoscopy clips, 144 pairs; \texttt{cecum\_t1\_a} raw metric depth RMSE in mm; Seed-1 checkpoint shown for Source-cam 1000, five-seed mean $20.16\pm0.25$\,mm in Table~\ref{tab:major3ablations}), StereoMIS (87 excised porcine robotic surgery clips across P1--P3, 2{,}088 pairs: 62 moving, 25 static $<0.05^\circ$ with live tissue/instrument motion), and SCARED (88 porcine laparoscopy clips across the 22 keyframes $\ge 100$ frames in the six available datasets, stride-4, 2{,}112 pairs). All benchmarks use unified $SO(3)$-projected RPE-r ($^\circ$) and pooled moving-clip Mag.\ (\%) $= 100 \times \sum \hat{\theta} / \sum \theta_{\text{gt}}$ (avoiding near-threshold per-clip ratio blow-up). Bold marks the best main learned model per column; diagnostic \texttt{NoSolver} ablation is excluded from bolding.}",
        r"\label{tab:realendoscopy}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{C3VD (6 clips, 144 pairs)} & \multicolumn{4}{c}{StereoMIS (87 clips, 2{,}088 pairs)} & \multicolumn{2}{c}{SCARED (88 clips, 2{,}112 pairs)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}\cmidrule(l){9-10}",
        r"Method & RPE-r & Mag. & Depth & All & Mov. & Stat. & Mag. & RPE-r & Mag. \\",
        r"\midrule",
    ] + body + [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    (GEN / "tab_real_endoscopy.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_tab_major3():
    m100 = json.loads(M100_PATH.read_text(encoding="utf-8"))["sequences"]

    def get_row(label, p100_p, n40_p, d40_p):
        p100 = compute_native100_metrics(p100_p, m100)
        n40 = compute_new40_metrics(n40_p)
        dn = dense_stats(d40_p)
        return {
            "label": label,
            "o_all": p100["all"], "o_mov": p100["moving"], "o_fix": p100["fixed"], "o_mag": p100["mag_pct"],
            "n_all": n40["all"], "n_fix": n40["fix4"], "n_mag": n40["mag_pct"],
            **dn,
        }

    s1 = get_row("Source-cam 1000 (s1)", CLOUD_EVAL / "source1000_existing100_pose/results.json", CLOUD_EVAL / "source1000_new40_dense_pose/results.json", CLOUD_EVAL / "source1000_new40_dense_pose/dense_results.json")
    s2 = get_row("Source-cam 1000 (s2)", FLAT / "source1000_seed2_existing100_pose_results.json", FLAT / "source1000_seed2_new40_dense_pose_results.json", FLAT / "source1000_seed2_new40_dense_pose_dense_results.json")
    s3 = get_row("Source-cam 1000 (s3)", FLAT / "source1000_seed3_existing100_pose_results.json", FLAT / "source1000_seed3_new40_dense_pose_results.json", FLAT / "source1000_seed3_new40_dense_pose_dense_results.json")
    s4 = get_row("Source-cam 1000 (s4)", FLAT / "source1000_seed4_existing100_pose_results.json", FLAT / "source1000_seed4_new40_dense_pose_results.json", FLAT / "source1000_seed4_new40_dense_pose_dense_results.json")
    s5 = get_row("Source-cam 1000 (s5)", FLAT / "source1000_seed5_existing100_pose_results.json", FLAT / "source1000_seed5_new40_dense_pose_results.json", FLAT / "source1000_seed5_new40_dense_pose_dense_results.json")

    mean_row = {"label": "Seeds 1--5 mean"}
    sd_row = {"label": "Seeds 1--5 SD ($\\pm$)"}
    for k in ["o_all", "o_mov", "o_fix", "o_mag", "n_all", "n_fix", "n_mag", "obs", "tis", "mae", "mean", "dir", "dep"]:
        vals = [s1[k], s2[k], s3[k], s4[k], s5[k]]
        mean_row[k] = st.mean(vals)
        sd_row[k] = st.stdev(vals)

    abl_specs = [
        ("NoCamera (\\texttt{camera=0})", "source1000_nocamera"),
        ("NoSolver$^\\dagger$ (\\texttt{solver\\_steps=0})", "source1000_nosolver"),
        ("Solver-1 (\\texttt{solver\\_steps=1})", "source1000_solver1"),
        ("NoGraph (\\texttt{graph\\_smooth=0})", "source1000_nograph"),
        ("NoTissue$^\\dagger$ (\\texttt{tissue=0})", "source1000_notissue"),
        ("NoObserved (\\texttt{observed=0})", "source1000_noobserved"),
        ("NoVariance (\\texttt{variance=0})", "source1000_novariance"),
        ("NoAnchor (\\texttt{anchor=0})", "source1000_noanchor"),
        ("NoScene (\\texttt{scene=0})", "source1000_noscene"),
        ("NoDepth (\\texttt{depth=0})", "source1000_nodepth"),
        ("NoLayers$^\\dagger$ (\\texttt{layers=0})", "source1000_nolayers"),
        ("NoVisibility (\\texttt{visibility=0})", "source1000_novisibility"),
        ("DefaultWeights (legacy weights)", "source1000_defaultweights"),
    ]
    abl_rows = [
        get_row(lbl, FLAT / f"{arm}_existing100_pose_results.json", FLAT / f"{arm}_new40_dense_pose_results.json", FLAT / f"{arm}_new40_dense_pose_dense_results.json")
        for lbl, arm in abl_specs
    ]

    rep_specs = [
        ("Seed-1 rerun-2 (s1 hardware rep.)", "source1000_seed1_rerun2"),
        ("NoLayers (s2)", "source1000_nolayers_s2"),
        ("NoLayers (s3)", "source1000_nolayers_s3"),
        ("NoSolver (s2)", "source1000_nosolver_s2"),
        ("NoTissue (s2)", "source1000_notissue_s2"),
    ]
    rep_rows = [
        get_row(lbl, FLAT / f"{arm}_existing100_pose_results.json", FLAT / f"{arm}_new40_dense_pose_results.json", FLAT / f"{arm}_new40_dense_pose_dense_results.json")
        for lbl, arm in rep_specs
    ]

    curve_specs = [
        ("Curve-s1 (1000u)", "source1000_curve_s1"),
        ("Curve-s1 (2000u)", "source1000_curve_s1_u2000"),
        ("Curve-s1 (3000u)", "source1000_curve_s1_u3000"),
        ("Curve-s1 (5000u)", "source1000_curve_s1_u5000"),
        ("Curve-s1 (7500u)", "source1000_curve_s1_u7500"),
        ("Curve-s1 (10000u)", "source1000_curve_s1_u10000"),
        ("Curve-s2 (1000u)", "source1000_curve_s2"),
        ("Curve-s2 (2000u)", "source1000_curve_s2_u2000"),
        ("Curve-s2 (3000u)", "source1000_curve_s2_u3000"),
        ("Curve-s2 (5000u)", "source1000_curve_s2_u5000"),
        ("Curve-s2 (7500u)", "source1000_curve_s2_u7500"),
        ("Curve-s2 (10000u)", "source1000_curve_s2_u10000"),
    ]
    curve_rows = [
        get_row(lbl, FLAT / f"{arm}_existing100_pose_results.json", FLAT / f"{arm}_new40_dense_pose_results.json", FLAT / f"{arm}_new40_dense_pose_dense_results.json")
        for lbl, arm in curve_specs
    ]
    s5k = get_row("Source-cam 5000 (s1)", CLOUD_EVAL / "source5000_existing100_pose/results.json", CLOUD_EVAL / "source5000_new40_dense_pose/results.json", CLOUD_EVAL / "source5000_new40_dense_pose/dense_results.json")

    def fmt_row(r):
        dir_s = f"{r['dir']:.1f}" if r.get("dir") is not None else "--"
        return (
            f"{r['label']} & {r['o_all']:.4f} & {r['o_mov']:.4f} & {r['o_fix']:.4f} & {r['o_mag']:.1f} & "
            f"{r['n_all']:.4f} & {r['n_fix']:.4f} & {r['n_mag']:.1f} & "
            f"{r['obs']:.2f} & {r['tis']:.2f} & {r['mae']:.3f} & {r['mean']:.3f} & {dir_s} & {r['dep']:.2f} \\\\"
        )

    id_row = {
        "label": "Identity / zero reference",
        "o_all": 0.0666, "o_mov": 0.1009, "o_fix": 0.0000, "o_mag": 0.0,
        "n_all": 0.8592, "n_fix": 0.0000, "n_mag": 0.0,
        "obs": 9.96, "tis": 7.41, "mae": 1.327, "mean": 0.000, "dir": None, "dep": 45.76,
    }

    lines = [
        r"\begin{table*}[!tbp]",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\caption{Controlled multi-seed reproducibility (five seeds plus hardware repeat), twelve isolated single-factor ablations plus legacy-weight control (\texttt{DefaultWeights}), independent-seed ablation replications, and same-seed continuation curves through 10{,}000 updates on the identical corrected 16-frame cache (Original-100 pose and Cross-Region-40 pose/dense). $\dagger$~Replicated across 2--3 independent seeds (replications block); remaining ablations are single-run (\texttt{s1}) diagnostics, so shifts within $\sim 1$--$2\times$ seed/rerun SD ($0.0018^\circ$/$0.0013^\circ$ Original-100 RPE-r, $0.66$\,mm CR-40 depth) cannot be interpreted in isolation. On C3VD \texttt{cecum\_t1\_a}, five baseline seeds span $19.87$--$20.42$\,mm ($20.16\pm0.25$\,mm); \texttt{NoCamera} degrades C3VD ($0.4178^\circ$, 23.44\,mm) without harming StereoMIS static ($0.0730^\circ$), \texttt{NoSolver} cuts StereoMIS static leakage across seeds ($0.0417^\circ$/$0.0405^\circ$), \texttt{NoDepth} degrades C3VD depth to 46.63\,mm, \texttt{NoLayers} lowers C3VD depth across three seeds ($18.96$/$18.98$/$18.93$\,mm) while raising CR-40 pose error, and 2{,}000u--10{,}000u continuations drive CR-40 displacement MAE below 1.0\,mm alongside an overall upward trend in fixed/static leakage ($0.0925^\circ$/$0.0953^\circ$ at 1k to $0.2429^\circ$/$0.2306^\circ$ at 10k on StereoMIS static).}",
        r"\label{tab:major3ablations}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Original-100 Pose ($^\circ$, \%)} & \multicolumn{3}{c}{Cross-Region-40 Pose} & \multicolumn{2}{c}{Flow EPE (px)} & \multicolumn{3}{c}{3D $\|s\|_2$ (mm / $^\circ$)} & Depth \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}\cmidrule(l){14-14}",
        r"Model / Variant & All & Mov. & Fix. & Mag. & All & Fix. & Mag. & Obs. & Tis. & MAE & Mean & Dir. & (mm) \\",
        r"\midrule",
        fmt_row(id_row),
        r"\midrule",
        r"\multicolumn{14}{@{}l}{\textit{Five-seed reproducibility on corrected cache (1{,}000 updates)}} \\",
        fmt_row(s1),
        fmt_row(s2),
        fmt_row(s3),
        fmt_row(s4),
        fmt_row(s5),
        fmt_row(mean_row),
        fmt_row(sd_row),
        r"\midrule",
        r"\multicolumn{14}{@{}l}{\textit{Isolated single-factor ablations \& weight control (Seed-1 initialization, 1{,}000 updates)}} \\",
    ] + [fmt_row(r) for r in abl_rows] + [
        r"\midrule",
        r"\multicolumn{14}{@{}l}{\textit{Hardware \& independent-seed ablation replications (1{,}000 updates)}} \\",
    ] + [fmt_row(r) for r in rep_rows] + [
        r"\midrule",
        r"\multicolumn{14}{@{}l}{\textit{Same-seed continuation curves (1{,}000u--10{,}000u across s1/s2 and prior 5{,}000u endpoint)}} \\",
    ] + [fmt_row(r) for r in curve_rows] + [
        fmt_row(s5k),
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    (GEN / "tab_major3_ablations.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_tab_major4_3dgs():
    g4 = load("major4_3dgs_results.json")
    mp = load("major4_pose_report.json")["sequences"]
    seqs = [
        ("Stop-and-go (camera)", "camera_05_rcm_stop_and_go__camera_only", "17.14 / 0.418"),
        ("Push mix.\\ 8\\,mm", "core_local_push_mixed_8.0mm__both", "25.16 / 0.592"),
        ("Peristalsis lat.\\ 2\\,mm", "core_peristalsis_lateral_2.0mm__both", "17.29 / 0.510"),
    ]
    lines = [
        r"\begin{table*}[!tbp]",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\caption{Controlled 3DGS pose-substitution evaluation on EgoDeform-Sim (7 identical test views, fixed 3DGS hyperparameters) comparing ground-truth poses, archived 61k XL poses (from Table~\ref{tab:renderprimary}), and corrected-data EgoRecon-XL checkpoints. Each cell reports PSNR (dB) / SSIM; all three zero-motion Identity runs failed backward rasterization due to empty Gaussian visibility. Sub-rows report input pose Mag.\ (\%) and translation direction cosine ($\cos_t$).}",
        r"\label{tab:major4_3dgs}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}",
        r"\toprule",
        r"Sequence & GT pose & Arch.\ 61k & Source-cam 1000 & Source-cam 5000 & World 1000 \\",
        r"\midrule",
    ]
    for label, key, arch_str in seqs:
        cells = [f"{g4[f'{key}__gtpose']['PSNR']:.2f} / {g4[f'{key}__gtpose']['SSIM']:.3f}", arch_str]
        for var in ("src1000", "src5000", "world1000"):
            r = g4[f"{key}__{var}"]
            cells.append(f"{r['PSNR']:.2f} / {r['SSIM']:.3f}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        sub = [
            "\\quad\\scriptsize{\\textit{Input pose Mag.\\ / $\\cos_t$}}",
            "\\scriptsize{100\\% / 1.00}",
            "--",
        ]
        for var in ("src1000", "src5000", "world1000"):
            d = mp[key][var]
            c_val = f"${d['trans_dir_cos_mean']:+.2f}$"
            sub.append(f"\\scriptsize{{{d['mag_ratio_pct']:.1f}\\% / {c_val}}}")
        lines.append(" & ".join(sub) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    (GEN / "tab_major4_3dgs.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_render_rows_updated():
    s4 = load("major4_simcol_4dgx_results.json")
    old_rows = (ROOT / "render_rows.tex").read_text(encoding="utf-8").splitlines()
    base_rows = [l for l in old_rows if l.strip() and not l.strip().startswith(r"\bottomrule")]

    def row(lbl, prefix, bold_rest=False):
        raw = s4[f"public_baselines/{prefix}/test/ours_7000/renders"]
        rst = s4[f"public_baselines/{prefix}/test/ours_7000/render_restored"]
        rp = f"{raw['PSNR']:.2f}"
        rs = f"{raw['SSIM']:.3f}"
        sp = f"\\textbf{{{rst['PSNR']:.2f}}}" if bold_rest else f"{rst['PSNR']:.2f}"
        ss = f"\\textbf{{{rst['SSIM']:.3f}}}" if bold_rest else f"{rst['SSIM']:.3f}"
        return f"{lbl} & {rp} & {rs} & {sp} & {ss} \\\\"

    lines = base_rows + [
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\textit{Corrected-data EgoRecon-XL (identical 7 views)}}\\ ",
        row("Source-cam 1000 L1 pose", "endo4dgx_simcol_src1000_l1", bold_rest=True),
        row("Source-cam 1000 L2 sup.", "endo4dgx_simcol_src1000_l2", bold_rest=False),
        row("Source-cam 5000 L1 pose", "endo4dgx_simcol_src5000_l1", bold_rest=False),
        r"\bottomrule",
    ]
    (GEN / "render_rows_updated.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_tab_protocols()
    build_tab_real_endoscopy()
    build_tab_major3()
    build_tab_major4_3dgs()
    build_render_rows_updated()
    print("All Major revision tables generated in", GEN)
