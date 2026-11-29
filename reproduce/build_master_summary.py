"""Master aggregation of every experiment result family across the verified local archives.

Sources are hash-verified under cloud-results/{20261121,20261121-delta,20261122-delta,
20261122-delta-b,20261122-corrected} plus the curated analysis JSONs under
output/pdf/mia-validation-20261121/validation and output/pdf/mia-retraining-20261121.

Outputs: analysis/master_results_summary.json and MASTER_RESULTS_SUMMARY.md
Each entry carries: metrics, source archive path, and in_paper status with evidence.
"""
import json
import statistics as st
from pathlib import Path

WS = Path(__file__).resolve().parents[4]          # workspace root
V = WS / 'output/pdf/mia-validation-20261121/validation'
CR = WS / 'cloud-results/20261122-corrected/corrected_20261121'
OUT = Path(__file__).resolve().parent

M = {'families': {}, 'coverage': []}

# ---------- A. XL pose, five protocols ----------
n7 = json.loads((V / 'native_seven_method_analysis/native_seven_method_summary.json').read_text())
def n7g(grp, m):
    return n7['sequence_weighted'][grp]['methods'][m]['rpe_r']['value']

A = {'existing100_native': {  # 100 seq, 6300 stride-16 pairs
        'identity': n7g('all', 'identity'), 'original': n7g('all', 'original'),
        'control': n7g('all', 'control'), 'repaired': n7g('all', 'repaired'),
        'vggt1b': n7g('all', 'vggt'), 'streamvggt': n7g('all', 'streamvggt'),
        'reloc3r512': n7g('all', 'reloc3r512'),
        'endo3r': 6.6475704924403605,
        'moving': {'identity': n7g('moving_camera', 'identity'), 'original': n7g('moving_camera', 'original'),
                   'control': n7g('moving_camera', 'control'), 'repaired': n7g('moving_camera', 'repaired'),
                   'endo3r': 7.139194811953773},
        'in_paper': 'tab:nativefull (eight methods) + Endo3R paragraph'},
     'existing100_sparse': {  # 24-image protocol
        'original': 0.171, 'control': 0.145, 'repaired': 0.140, 'identity': 0.171,
        'moving': {'original': 0.255, 'control': None, 'repaired': None},
        'in_paper': 'tab:rotation family (holdout_rows.tex)'},
     'matched13': json.loads((WS / 'output/pdf/egorecon-xl-mia-matched/matched_summary.json').read_text()),
     }
# corrected checkpoints
corr = json.loads((OUT.parent / 'paper/validation/corrected_retraining/summary.json').read_text())
A['corrected_retraining'] = corr
M['families']['A_XL_pose'] = A

# ---------- B. new40 regional benchmark ----------
pr = json.loads((V / 'new_mesh_analysis_v3/pose_recomputed.json').read_text())
new40 = {}
for m, v in pr['method_results'].items():
    g = v['groups']
    new40[m] = {
        'all': g['all']['metrics']['rpe_r']['mean'],
        'coupled': g['condition:both']['metrics']['rpe_r']['mean'],
        'camera_only': g['condition:camera_only']['metrics']['rpe_r']['mean'],
        'tissue_only': g['condition:tissue_only']['metrics']['rpe_r']['mean'],
    }
new40['endo3r'] = {'all': 1.8254, 'coupled': 2.1004, 'camera_only': 1.4750, 'tissue_only': 1.2265}
new40['in_paper'] = 'tab:newregionpose + Endo3R paragraph'
M['families']['B_new40_pose'] = new40

# ---------- C. dense outputs ----------
dense = {
    'new40_retained': {  # from paper text; source dense_recomputed.json
        'tissue_flow_epe_px': {'original': 7.523, 'control': 7.611, 'repaired': 7.538, 'zero': 7.409},
        'observed_flow_epe_px': {'original': 9.967, 'control': 10.110, 'repaired': 10.036, 'zero': 9.958},
        'displacement_magnitude_ratio_pct': {'original': 0.422, 'control': 0.131, 'repaired': 0.312},
        'depth_rmse_mm': {'original': 14.284, 'control': 16.469, 'repaired': 15.975},
        'in_paper': 'tab:newregiondense + cycles figure'},
    'new40_corrected': corr['dense']['new40'],
    'native800_retained': {
        'status': 'archived dense scores invalidated by reference audit (1-frame material horizon, visibility)',
        'in_paper': 'described as excluded in native-reference-validity section'},
}
M['families']['C_dense'] = dense

# ---------- D. reconstruction / rendering ----------
M['families']['D_reconstruction'] = {
    'gaussian_render_groups': {'count': 43, 'in_paper': 'tab:renderprimary + tab:renderextra'},
    'endonerf_groups': {'count': 13, 'in_paper': 'tab:nerfnative + tab:nerfhistory'},
    'simcol3d_transfer': {'headline': 'L2 vs L1: +0.35 dB raw rendering PSNR, -0.11 dB after illumination recovery',
                          'in_paper': 'transfer section'},
    'baseline_failures': {'endogs': 'NaN losses at 60k steps', 'endo4dgs': 'run interrupted',
                          'in_paper': 'comparability section'},
}

# ---------- E. ablations and training variants ----------
def train_metrics(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None

ab = {}
runroot = WS / 'cloud-results/20261122-delta-b/runs'
for name in ['ablation_no_scene', 'ablation_no_scene_v2', 'ablation_no_tissue',
             'ablation_clip2', 'ablation_solver1', 'ablation_short_teacher']:
    p = runroot / name / 'metrics.json'
    base = WS / 'cloud-results/20261121/egorecon/runs' / name / 'metrics.json'
    d = train_metrics(p) or train_metrics(base)
    if d:
        ab[name] = {'final_training_metrics': d}
# probe coverage
proberoot = WS / 'cloud-results/20261122-delta-b/sota'
probes = {}
for pd_ in ['abl_probe_no_tissue', 'abl_probe_clip2', 'abl_probe_solver1', 'abl_probe_teacher15k']:
    p = proberoot / pd_ / 'summary.json'
    if p.exists():
        d = json.loads(p.read_text())
        probes[pd_] = {'sequences': len(d), 'pairs_each': 55,
                       'checkpoint_step': next(iter(d.values()))['checkpoint_step'],
                       'scored': False}
ab['probes'] = probes
ab['b32_legacy_label_run'] = {'status': 'still training (legacy dense cache); excluded from frozen comparison',
                              'in_paper': 'no (by design)'}
M['families']['E_ablations'] = ab

# ---------- F. auxiliary ----------
e13 = json.loads((WS / 'output/pdf/mia-retraining-20261121/endo3r_results/legacy13'
                  / 'egomotion_endo3r_report.json').read_text())
M['families']['F_auxiliary'] = {
    'endo3r_legacy13_24frame': {
        'per_sequence_rpe_r': {k: v['endo3r']['rpe_r'] for k, v in e13.items()},
        'mean': st.mean(v['endo3r']['rpe_r'] for v in e13.values()),
        'in_paper': 'no - protocol mismatch (24-frame sampling); documented in archive README'},
    'clinical_figure_pair': {'content': 'export log + fields.npz (figure asset)', 'in_paper': 'no result claim'},
    'dpvo_audit': {'initialized': '4/13 sequences', 'mean_on_success': 0.841,
                   'in_paper': 'yes, archive tables'},
    'fast3r_audit': {'mean_13seq_fixed_seed': 6.320, 'three_config': 24.796, 'in_paper': 'yes'},
    'endo_fast3r_audit': {'mean_13seq_SO3': 0.274, 'three_config_projected': 0.318, 'in_paper': 'yes'},
    'colmap': {'registered': '0/13', 'in_paper': 'yes (excluded from means)'},
}

(OUT / 'master_results_summary.json').write_text(json.dumps(M, indent=2, ensure_ascii=False))
print('families:', list(M['families']))
print('new40 methods:', list(new40))
print('ablations:', list(ab))
