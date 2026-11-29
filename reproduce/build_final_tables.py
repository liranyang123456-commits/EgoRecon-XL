"""Build the restructured, nature-skills-aligned MIA manuscript with verified DVGT-1 results.

Reads verified JSON outputs directly from:
  - dvgt1_evidence/{matched13,new40,native100}/results.json
  - cloud-results/20261122-corrected/corrected_20261121/
  - existing audited table rows in this directory

Generates deduplicated, publication-ready LaTeX tables and compiles the
restructured 5-section Experiments + Appendix manuscript.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
DVGT = ROOT / "dvgt1_evidence"
CLOUD = WORKSPACE / "cloud-results" / "20261122-corrected" / "corrected_20261121"
MANIFEST_100 = WORKSPACE / "output" / "pdf" / "mia-validation-20261121" / "validation" / "full_native_external_manifest.json"
GEN = ROOT / "tables_final"
GEN.mkdir(exist_ok=True)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def compute_native100_metrics(results_path: Path, manifest_seqs: dict) -> dict:
    d = load_json(results_path)
    seqs = d["sequences"]
    all_v = [r["rpe_r"] for r in seqs.values()]
    mov_v = [r["rpe_r"] for r in seqs.values() if r["rotation_ratio"] is not None]
    fix_v = [r["rpe_r"] for r in seqs.values() if r["rotation_ratio"] is None]
    cam_v = [r["rpe_r"] for k, r in seqs.items() if k.endswith("__camera_only")]
    cpl_v = [r["rpe_r"] for k, r in seqs.items() if k.endswith("__both")]
    ratios = [r["rotation_ratio"] for r in seqs.values() if r["rotation_ratio"] is not None]
    # Note: Endo3R stored rotation_ratio in percent (e.g. 88.2), while others store fraction (e.g. 0.559 or 2.565).
    # Distinguish robustly via mean vs median or provenance; verify explicitly.
    is_endo3r = "endo3r" in str(results_path).lower()
    mag_pct = st.mean(ratios) if is_endo3r else 100.0 * st.mean(ratios)

    # Equal 6 moving full-trajectory group weighting (Prog.)
    by_trace: dict[str, list[float]] = {}
    for sid, r in seqs.items():
        if r["rotation_ratio"] is not None:
            tr = manifest_seqs[sid]["gt_camera_trace_sha256"]
            by_trace.setdefault(tr, []).append(r["rpe_r"])
    assert len(by_trace) == 6, f"Expected 6 moving traces, got {len(by_trace)}"
    prog = st.mean(st.mean(v) for v in by_trace.values())

    # 32 matched camera-only vs coupled pairs
    cam_by_scene = {k.split("__")[0]: r["rpe_r"] for k, r in seqs.items() if k.endswith("__camera_only")}
    m_cam, m_cpl, deltas = [], [], []
    w = i_cnt = t_cnt = 0
    for k, r in seqs.items():
        if k.endswith("__both"):
            sc = k.split("__")[0]
            if sc in cam_by_scene:
                c0, b0 = cam_by_scene[sc], r["rpe_r"]
                m_cam.append(c0)
                m_cpl.append(b0)
                diff = b0 - c0
                deltas.append(diff)
                if abs(diff) < 1e-12:
                    t_cnt += 1
                elif diff > 0:
                    w += 1
                else:
                    i_cnt += 1
    assert len(deltas) == 32, f"Expected 32 matched pairs, got {len(deltas)}"
    return {
        "all": st.mean(all_v),
        "moving": st.mean(mov_v),
        "fixed": st.mean(fix_v),
        "cam34": st.mean(cam_v),
        "cpl32": st.mean(cpl_v),
        "prog": prog,
        "mag_pct": mag_pct,
        "matched_cam32": st.mean(m_cam),
        "matched_cpl32": st.mean(m_cpl),
        "matched_delta": st.mean(deltas),
        "worsened": w,
        "improved": i_cnt,
        "tied": t_cnt,
    }


def compute_new40_metrics(results_path: Path) -> dict:
    d = load_json(results_path)
    seqs = d["sequences"]
    all_v = [r["rpe_r"] for r in seqs.values()]
    cam_v = [r["rpe_r"] for k, r in seqs.items() if k.endswith("__camera_only")]
    cpl_v = [r["rpe_r"] for k, r in seqs.items() if k.endswith("__both")]
    fix_v = [r["rpe_r"] for k, r in seqs.items() if k.endswith("__tissue_only")]
    mov_v = cam_v + cpl_v
    ratios = [r["rotation_ratio"] for r in seqs.values() if r["rotation_ratio"] is not None]
    assert len(all_v) == 40 and len(cam_v) == 12 and len(cpl_v) == 24 and len(fix_v) == 4 and len(mov_v) == 36
    return {
        "all": st.mean(all_v),
        "cam12": st.mean(cam_v),
        "cpl24": st.mean(cpl_v),
        "fix4": st.mean(fix_v),
        "mov36": st.mean(mov_v),
        "mag_pct": 100.0 * st.mean(ratios),
    }


def build_all_tables() -> dict:
    m100_seqs = load_json(MANIFEST_100)["sequences"]

    # Load verified corrected-XL, Endo3R, and DVGT-1 native100 metrics
    n100_src1k = compute_native100_metrics(CLOUD / "corrected_evaluation/source1000_existing100_pose/results.json", m100_seqs)
    n100_src5k = compute_native100_metrics(CLOUD / "corrected_evaluation/source5000_existing100_pose/results.json", m100_seqs)
    n100_wld1k = compute_native100_metrics(CLOUD / "corrected_evaluation/world1000_existing100_pose/results.json", m100_seqs)
    n100_endo3r = compute_native100_metrics(CLOUD / "endo3r_existing100/results.json", m100_seqs)
    n100_dvgt1 = compute_native100_metrics(DVGT / "native100/results.json", m100_seqs)

    # Load verified new40 metrics
    n40_src1k = compute_new40_metrics(CLOUD / "corrected_evaluation/source1000_new40_dense_pose/results.json")
    n40_src5k = compute_new40_metrics(CLOUD / "corrected_evaluation/source5000_new40_dense_pose/results.json")
    n40_wld1k = compute_new40_metrics(CLOUD / "corrected_evaluation/world1000_new40_dense_pose/results.json")
    n40_dvgt1 = compute_new40_metrics(DVGT / "new40/results.json")

    # Load verified matched13 DVGT-1 metrics
    m13_dvgt = load_json(DVGT / "matched13/results.json")

    # Sanity assertions against paper headline numbers
    assert abs(n100_src1k["all"] - 0.0582) < 1e-4
    assert abs(n100_wld1k["all"] - 0.0579) < 1e-4
    assert abs(n100_endo3r["prog"] - 6.9976) < 1e-4

    # ------------------------------------------------------------------
    # Table 1: Protocol & Model Matrix (NEW, for Section 4.1)
    # ------------------------------------------------------------------
    tab_protocols = r"""\begin{table*}[!tbp]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.08}
\caption{Summary of evaluation benchmarks and roles. Main-text conclusions rely on full native-duration pose coverage (Original-100), corrected complete-cycle cross-region pose and dense benchmarks (Cross-Region-40), and matched SimCol3D rendering transfer. Historical sparse-sampling audits and mixed-split archives are retained in Appendices~\ref{app:sparse}--\ref{app:render}.}
\label{tab:protocols}
\begin{tabular}{@{}lllll@{}}
\toprule
Benchmark & Scope (Seqs / Pairs) & Sampling \& Context & Reference Scope & Role \\
\midrule
Original-100 (Native) & 100 / 6{,}300 (c2 cecum) & Stride-16 (33.6\,s), 9-fr.\ win. & Pose verified ($3.6{\times}10^{-15}$) & Main pose \& leakage (Sec.~\ref{sec:mainbench}) \\
Cross-Region-40 & 40 / 640 (c2 desc./sigm.) & Stride-16 (8.5\,s), 2$\times$9-fr.\ win. & Pose + 16-fr.\ dense + depth & Cross-region pose/dense (Sec.~\ref{sec:mainbench}) \\
SimCol3D S1 Transfer & 1 / 7 matched views & 50 frames ($475{\times}475$) & Photometric PSNR / SSIM & Downstream transfer (Sec.~\ref{sec:recon}) \\
Sparse-24 Audit & 100 / 2{,}300 (c2 cecum) & 24 frames (32/64-fr.\ gaps) & Pose only (legacy repair) & Ablations \& App.~\ref{app:sparse} \\
Matched-13 Archive & 13 / 299 (6 train, 3 test) & 24 frames (32/64-fr.\ gaps) & Pose + Sim(3) ATE (10 methods) & Full external archive (App.~\ref{app:external}) \\
\bottomrule
\end{tabular}
\end{table*}
"""
    (GEN / "tab_protocols.tex").write_text(tab_protocols, encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 2: Unified Native-100 Pose Table (12 rows: Identity + 3 Legacy XL + 3 Corrected XL + 5 External)
    # ------------------------------------------------------------------
    tab_nativefull = rf"""\begin{{table}}[!tbp]
\caption{{Unified twelve-row pose comparison on the full native-duration Original-100 benchmark (100 sequences, 6{{,}}300 unique stride-16 pairs spanning 33.6\,s). RPE-r is in degrees; Moving/Fixed subsets contain 66/34 sequences. Prog.\ weights all six moving full-trajectory groups equally. Mag.\ is the moving-sequence mean predicted/reference rotation magnitude (\%). All learned models except pairwise Reloc3r-512 use nine-frame windows with identical raw RGB, frame IDs, timestamps, and tail-pair ownership. External translations are withheld (independent window gauges). Bold marks the best learned value per error column.}}
\label{{tab:nativefull}}
\footnotesize
\setlength{{\tabcolsep}}{{1.5pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}lrrrrr@{{}}}}
\toprule
Method & All & Moving & Fixed & Prog. & Mag. \\
\midrule
Identity (zero motion) & 0.0666 & 0.1009 & 0.0000 & 0.3165 & 0.0 \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Legacy EgoRecon-XL (legacy dense cache)}}}}\\
Original (100k) & 0.0662 & 0.0960 & \textbf{{0.0083}} & 0.3169 & 12.1 \\
Control (1000u) & 0.0873 & \textbf{{0.0706}} & 0.1198 & 0.3193 & 138.1 \\
Repaired (1000u) & 0.1004 & 0.0858 & 0.1289 & 0.3298 & 157.2 \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Corrected-data EgoRecon-XL (regenerated 16-frame cache)}}}}\\
Source-cam 1000 & 0.0582 & 0.0801 & 0.0159 & 0.3143 & 55.9 \\
Source-cam 5000 & 0.0672 & 0.0873 & 0.0282 & \textbf{{0.3110}} & 40.5 \\
World 1000 & \textbf{{0.0579}} & 0.0797 & 0.0155 & 0.3119 & 51.5 \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Pretrained external baselines (same nine-frame / pair manifests)}}}}\\
DVGT-1 & {n100_dvgt1['all']:.4f} & {n100_dvgt1['moving']:.4f} & {n100_dvgt1['fixed']:.4f} & {n100_dvgt1['prog']:.4f} & {n100_dvgt1['mag_pct']:.1f} \\
Reloc3r-512 & 0.7621 & 0.6755 & 0.9301 & 1.0356 & 855.7 \\
VGGT-1B & 0.9243 & 0.7738 & 1.2165 & 0.9980 & 898.4 \\
StreamVGGT & 1.0503 & 0.8599 & 1.4201 & 0.9849 & 1035.2 \\
Endo3R & 6.6476 & 7.1392 & 5.6932 & 6.9976 & 88.2 \\
\bottomrule
\end{{tabular*}}
\end{{table}}
"""
    (GEN / "tab_nativefull.tex").write_text(tab_nativefull, encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 3: Unified Matched Tissue Intervention (32 pairs, Original-100 Native)
    # ------------------------------------------------------------------
    tab_nativetissue = rf"""\begin{{table}}[!tbp]
\caption{{Native pose error under tissue intervention on Original-100. Camera-only (34) and coupled (32) are descriptive subsets; Paired Cam.\ and $\Delta$ use the 32 matched camera-only/coupled twins ($\Delta = \text{{Coupled}} - \text{{Paired Cam.}}$, in degrees). Twins share identical GT camera traces, timestamps, and calibration; only tissue deformation changes image content.}}
\label{{tab:nativetissue}}
\footnotesize
\setlength{{\tabcolsep}}{{1.5pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}lrrrr@{{}}}}
\toprule
Method & Cam.\ (34) & Coupled (32) & Paired Cam. & $\Delta$ \\
\midrule
Original (100k) & 0.1144 & 0.0764 & 0.0749 & +0.0015 \\
Control (1000u) & 0.0772 & 0.0636 & 0.0325 & +0.0311 \\
Repaired (1000u) & 0.0873 & 0.0841 & 0.0424 & +0.0417 \\
\midrule
Source-cam 1000 & {n100_src1k['cam34']:.4f} & {n100_src1k['cpl32']:.4f} & {n100_src1k['matched_cam32']:.4f} & +{n100_src1k['matched_delta']:.4f} \\
Source-cam 5000 & {n100_src5k['cam34']:.4f} & {n100_src5k['cpl32']:.4f} & {n100_src5k['matched_cam32']:.4f} & +{n100_src5k['matched_delta']:.4f} \\
World 1000 & {n100_wld1k['cam34']:.4f} & {n100_wld1k['cpl32']:.4f} & {n100_wld1k['matched_cam32']:.4f} & +{n100_wld1k['matched_delta']:.4f} \\
\midrule
DVGT-1 & {n100_dvgt1['cam34']:.4f} & {n100_dvgt1['cpl32']:.4f} & {n100_dvgt1['matched_cam32']:.4f} & +{n100_dvgt1['matched_delta']:.4f} \\
Reloc3r-512 & 0.2466 & 1.1313 & 0.1628 & +0.9685 \\
VGGT-1B & 0.1864 & 1.3979 & 0.1001 & +1.2978 \\
StreamVGGT & 0.1854 & 1.5765 & 0.1211 & +1.4553 \\
Endo3R & {n100_endo3r['cam34']:.4f} & {n100_endo3r['cpl32']:.4f} & {n100_endo3r['matched_cam32']:.4f} & +{n100_endo3r['matched_delta']:.4f} \\
\bottomrule
\end{{tabular*}}
\end{{table}}
"""
    (GEN / "tab_nativetissue.tex").write_text(tab_nativetissue, encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 4: Unified Cross-Region-40 Pose Table (12 rows, FIXED caption 36 moving!)
    # ------------------------------------------------------------------
    tab_newregionpose = rf"""\begin{{table}}[!tbp]
\caption{{Unified Cross-Region-40 pose benchmark on two held-out c2 regions (descending and sigmoid colon; 40 sequences, 640 unique stride-16 pairs). Cam., Coupled, and Fixed contain 12 camera-only, 24 coupled, and 4 tissue-only sequences (36 moving-camera sequences in total). RPE-r is in degrees; Mag.\ is the 36-sequence mean predicted/reference rotation magnitude (\%). All methods complete 40/40 sequences using identical raw RGB, frame IDs, and timestamps. Bold marks the lowest learned value per error column; Original achieves low All/Coupled/Fixed scores via near-zero rotation collapse (7.9\% magnitude). Corrected-data XL evaluates this fixed benchmark as a development-informed holdout retest.}}
\label{{tab:newregionpose}}
\footnotesize
\setlength{{\tabcolsep}}{{1.5pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}lrrrrr@{{}}}}
\toprule
Method & All & Cam. & Coupled & Fixed & Mag. \\
 & (40) & (12) & (24) & (4) & (\%) \\
\midrule
Identity (zero motion) & 0.8592 & 0.9546 & 0.9546 & 0.0000 & 0.0 \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Legacy EgoRecon-XL}}}}\\
Original (100k) & \textbf{{0.8707}} & 0.9602 & \textbf{{0.9602}} & \textbf{{0.0652}} & 7.9 \\
Control (1000u) & 0.9263 & 0.9873 & 1.0041 & 0.2766 & 31.2 \\
Repaired (1000u) & 0.9326 & 0.9977 & 1.0103 & 0.2716 & 31.6 \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Corrected-data EgoRecon-XL}}}}\\
Source-cam 1000 & {n40_src1k['all']:.4f} & {n40_src1k['cam12']:.4f} & {n40_src1k['cpl24']:.4f} & {n40_src1k['fix4']:.4f} & {n40_src1k['mag_pct']:.1f} \\
Source-cam 5000 & {n40_src5k['all']:.4f} & {n40_src5k['cam12']:.4f} & {n40_src5k['cpl24']:.4f} & {n40_src5k['fix4']:.4f} & {n40_src5k['mag_pct']:.1f} \\
World 1000 & {n40_wld1k['all']:.4f} & {n40_wld1k['cam12']:.4f} & {n40_wld1k['cpl24']:.4f} & {n40_wld1k['fix4']:.4f} & {n40_wld1k['mag_pct']:.1f} \\
\midrule
\multicolumn{{6}}{{@{{}}l}}{{\textit{{Pretrained external baselines}}}}\\
DVGT-1 & {n40_dvgt1['all']:.4f} & {n40_dvgt1['cam12']:.4f} & {n40_dvgt1['cpl24']:.4f} & {n40_dvgt1['fix4']:.4f} & {n40_dvgt1['mag_pct']:.1f} \\
StreamVGGT & 1.2974 & \textbf{{0.7857}} & 1.5622 & 1.2438 & 205.1 \\
Reloc3r-512 & 1.5852 & 0.8757 & 1.9386 & 1.5930 & 255.8 \\
VGGT-1B & 1.6533 & 0.9460 & 2.0241 & 1.5505 & 237.7 \\
Endo3R & 1.8254 & 1.4750 & 2.1004 & 1.2265 & 275.5 \\
\bottomrule
\end{{tabular*}}
\end{{table}}
"""
    (GEN / "tab_newregionpose.tex").write_text(tab_newregionpose, encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 5: Unified Cross-Region-40 Dense Table (merging Legacy + Corrected XL)
    # ------------------------------------------------------------------
    tab_newregiondense = r"""\begin{table}[!tbp]
\caption{Unified dense motion and depth evaluation on all 640 Cross-Region-40 pairs using corrected 16-frame material targets and target $z$-buffer visibility. Obs./Cam./Tis.\ are observed, physical camera, and residual tissue image-flow endpoint error (EPE, px). 3D $\|s\|_2$ reports displacement-magnitude mean absolute error (MAE) and mean predicted magnitude (mm; reference mean 1.327\,mm); Dir.\ is mean 3D direction error (deg; withheld for legacy world-basis checkpoints on rotated sigmoid views). Depth is source-valid root-mean-square error (RMSE, mm). Bold marks the best learned value per column.}
\label{tab:newregiondense}
\footnotesize
\setlength{\tabcolsep}{1.2pt}
\renewcommand{\arraystretch}{1.08}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{2D Flow EPE (px)} & \multicolumn{2}{c}{3D $\|s\|_2$ (mm)} & & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
Model & Obs. & Cam. & Tis. & MAE & Mean & Dir. & Depth \\
\midrule
Zero reference & 9.96 & 4.66 & 7.41 & 1.327 & 0.000 & -- & 45.76 \\
\midrule
\multicolumn{8}{@{}l}{\textit{Legacy EgoRecon-XL (legacy dense cache)}}\\
Original (100k) & 9.97 & \textbf{4.67} & \textbf{7.52} & 1.324 & $<$0.007 & -- & 14.28 \\
Control (1000u) & 10.11 & 4.87 & 7.61 & 1.326 & $<$0.007 & -- & 16.47 \\
Repaired (1000u) & 10.04 & 4.87 & 7.54 & 1.325 & $<$0.007 & -- & 15.98 \\
\midrule
\multicolumn{8}{@{}l}{\textit{Corrected-data EgoRecon-XL (16-frame cache)}}\\
Source-cam 1000 & \textbf{9.92} & 4.72 & 7.56 & 1.263 & 0.104 & 88.4 & \textbf{13.03} \\
Source-cam 5000 & 10.35 & 4.72 & 8.43 & \textbf{1.079} & \textbf{0.517} & \textbf{86.8} & 13.14 \\
World 1000 & \textbf{9.92} & 4.72 & 7.54 & 1.264 & 0.100 & 88.1 & 13.21 \\
\bottomrule
\end{tabular*}
\end{table}
"""
    (GEN / "tab_newregiondense.tex").write_text(tab_newregiondense, encoding="utf-8")

    # ------------------------------------------------------------------
    # Appendix B Tables: Updated Matched-13 with SO(3)-verified DVGT-1!
    # ------------------------------------------------------------------
    s13 = m13_dvgt["sequences"]
    sum13 = m13_dvgt["summary"]

    # 1) Held-out 3 configurations (tab:rotation)
    old_held = (ROOT / "baseline_heldout_extended_rows.tex").read_text(encoding="utf-8").splitlines()
    dvgt_held_row = (
        f"DVGT-1 & {s13['core_centerline_shift_lateral_4.0mm__both']['rpe_r']:.3f} "
        f"& {s13['core_local_push_lateral_4.0mm__both']['rpe_r']:.3f} "
        f"& {s13['core_peristalsis_lateral_8.0mm__both']['rpe_r']:.3f} "
        f"& {sum13['heldout3_mean_rpe_r']:.3f} "
        f"& {sum13['heldout3_mean_ate_mm']:.3f} \\\\"
    )
    # Insert DVGT-1 right after Endo-FASt3r (before XL original)
    new_held = []
    for line in old_held:
        if line.startswith("XL original"):
            new_held.append(dvgt_held_row)
        new_held.append(line)
    (GEN / "baseline_heldout_extended_rows_dvgt.tex").write_text("\n".join(new_held) + "\n", encoding="utf-8")

    # 2) Coupled-9 archive (tab:archive)
    old_cpl = (ROOT / "baseline_coupled_rows.tex").read_text(encoding="utf-8").splitlines()
    cpl_order = [
        "core_centerline_shift_lateral_4.0mm__both",
        "core_inflation_mixed_2.0mm__both",
        "core_local_push_lateral_4.0mm__both",
        "core_local_push_mixed_0.5mm__both",
        "core_local_push_mixed_8.0mm__both",
        "core_peristalsis_lateral_2.0mm__both",
        "core_peristalsis_lateral_8.0mm__both",
        "core_respiration_optical_4.0mm__both",
        "core_torsion_optical_1.0mm__both",
    ]
    dvgt_cpl_row = "DVGT-1 & " + " & ".join(f"{s13[k]['rpe_r']:.3f}" for k in cpl_order) + f" & {sum13['coupled9_mean_rpe_r']:.3f} \\\\"
    new_cpl = []
    for line in old_cpl:
        if line.startswith("XL original"):
            new_cpl.append(dvgt_cpl_row)
        new_cpl.append(line)
    (GEN / "baseline_coupled_rows_dvgt.tex").write_text("\n".join(new_cpl) + "\n", encoding="utf-8")

    # 3) Control-4 + Complete + All-13 archive (tab:archivecontrols)
    old_ctrl = (ROOT / "baseline_control_rows.tex").read_text(encoding="utf-8").splitlines()
    ctrl_order = [
        "camera_05_rcm_stop_and_go__camera_only",
        "core_bending_lateral_0.5mm__tissue_only",
        "core_peristalsis_lateral_2.0mm__camera_only",
        "static_relative__static_static",
    ]
    dvgt_ctrl_row = (
        "DVGT-1 & "
        + " & ".join(f"{s13[k]['rpe_r']:.3f}" for k in ctrl_order)
        + f" & {sum13['control4_mean_rpe_r']:.3f} & 13/13 & {sum13['all13_mean_rpe_r']:.3f} \\\\"
    )
    new_ctrl = []
    for line in old_ctrl:
        if line.startswith("XL original"):
            new_ctrl.append(dvgt_ctrl_row)
        new_ctrl.append(line)
    (GEN / "baseline_control_rows_dvgt.tex").write_text("\n".join(new_ctrl) + "\n", encoding="utf-8")

    summary_out = {
        "dvgt1_matched13": sum13,
        "dvgt1_new40": n40_dvgt1,
        "dvgt1_native100": n100_dvgt1,
        "source1000_native100": n100_src1k,
        "source5000_native100": n100_src5k,
        "world1000_native100": n100_wld1k,
        "endo3r_native100": n100_endo3r,
    }
    (GEN / "verified_unified_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print("Generated all unified tables cleanly in", GEN)
    return summary_out


if __name__ == "__main__":
    build_all_tables()
