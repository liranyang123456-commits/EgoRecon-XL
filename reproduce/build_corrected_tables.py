"""Build corrected-retraining tables and text numbers from verified downloaded results.

Inputs (hash-verified under cloud-results/20261122-corrected/):
  corrected_evaluation/{source1000,source5000,world1000}_{new40_dense_pose,existing100_pose}/
      results.json, dense_results.json, provenance.json
  endo3r_existing100/results.json

Outputs (into paper/validation/corrected_retraining/):
  corrected_pose_table.tex   -- three corrected checkpoints on both benchmarks
  corrected_dense_table.tex  -- dense metrics on new40 for corrected checkpoints
  summary.json               -- all numbers used by the manuscript text
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # output/pdf/mia-retraining-20261121
CLOUD = ROOT.parents[2] / 'cloud-results' / '20261122-corrected' / 'corrected_20261121'
OUT = ROOT / 'paper' / 'validation' / 'corrected_retraining'
OUT.mkdir(parents=True, exist_ok=True)

STAGES = {
    'source1000': ('source1000_new40_dense_pose', 'source1000_existing100_pose'),
    'source5000': ('source5000_new40_dense_pose', 'source5000_existing100_pose'),
    'world1000': ('world1000_new40_dense_pose', 'world1000_existing100_pose'),
}
COND = ['condition:both', 'condition:camera_only', 'condition:tissue_only']


def load(stage):
    d = json.loads((CLOUD / 'corrected_evaluation' / stage / 'results.json').read_text())
    return d


def gmean(d, group, key):
    m = d['groups'][group]['metrics'][key]
    return m.get('mean')


def fmt(x, nd=4):
    return '--' if x is None else f'{x:.{nd}f}'


def dense_cells(vals):
    nd = (2, 2, 2, 3, 3, 1, 2)
    return ' & '.join('--' if v is None else f'{v:.{n}f}' for v, n in zip(vals, nd))


summary = {'pose': {}, 'dense': {}, 'endo3r_existing100': {}}

# ---------------- pose table ----------------
rows = []
for name, (n40, e100) in STAGES.items():
    for scope, stage in (('new40', n40), ('existing100', e100)):
        p = CLOUD / 'corrected_evaluation' / stage
        if not p.exists():
            continue
        d = load(stage)
        both, cam, tis = (gmean(d, c, 'rpe_r') for c in COND)
        n_b = d['groups']['condition:both']['n_success']
        n_c = d['groups']['condition:camera_only']['n_success']
        n_t = d['groups']['condition:tissue_only']['n_success']
        allm = gmean(d, 'all', 'rpe_r')
        mov = (both * n_b + cam * n_c) / (n_b + n_c) if cam is not None else None
        ratio = gmean(d, 'all', 'rotation_ratio')
        ident = gmean(d, 'all', 'identity_rpe_r')
        rows.append((name, scope, allm, mov, tis, ratio, ident))
        summary['pose'][f'{name}_{scope}'] = {
            'all': allm, 'moving': mov, 'coupled': both, 'camera_only': cam,
            'tissue_only_false_rotation': tis, 'rotation_ratio': ratio,
            'identity_all': ident,
            'n': (n_b + n_c + n_t,),
        }

label = {'source1000': 'Source-cam 1000', 'source5000': 'Source-cam 5000',
         'world1000': 'World 1000'}
lines = [
    r'\begin{table}[t]', r'\centering',
    r'\caption{Corrected-data retraining evaluated with the frozen native manifests. '
    r'Existing-100 uses the original held-out mesh (100 sequences, 6300 stride-16 pairs); '
    r'new-40 uses the two held-out regional meshes (40 sequences, 640 pairs). '
    r'RPE-r in degrees; Moving couples the coupled and camera-only subsets (66 or 24 sequences); '
    r'Fixed lists false rotation on tissue-only sequences. Ratio is the moving-sequence mean '
    r'predicted/reference rotation magnitude. Identity is recomputed on identical inputs.}',
    r'\label{tab:correctedpose}', r'\footnotesize', r'\setlength{\tabcolsep}{3.2pt}',
    r'\begin{tabular}{@{}llrrrrr@{}}', r'\toprule',
    r'Checkpoint & Benchmark & All & Moving & Fixed & Ratio & Identity \\', r'\midrule',
]
for name, scope, allm, mov, tis, ratio, ident in rows:
    pct = '--' if ratio is None else f'{100 * ratio:.1f}'
    lines.append(f'{label[name]} & {scope} & {fmt(allm)} & {fmt(mov)} & {fmt(tis)} & {pct} & {fmt(ident)} \\\\')
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(OUT / 'corrected_pose_table.tex').write_text('\n'.join(lines) + '\n', encoding='utf8')

# ---------------- dense table (new40) ----------------
dkeys = ['observed_flow_epe_px', 'physical_camera_flow_epe_px', 'physical_tissue_flow_epe_px',
         'scene_magnitude_mae_mm', 'scene_magnitude_mm', 'scene_direction_error_degrees',
         'depth_source_valid_rmse_mm']
zkeys = ['zero_observed_flow_epe_px', 'zero_physical_camera_flow_epe_px', 'zero_physical_tissue_flow_epe_px',
         'zero_scene_magnitude_mae_mm', None, None, 'zero_depth_source_valid_rmse_mm']
dlines = [
    r'\begin{table}[t]', r'\centering',
    r'\caption{Dense outputs of the corrected-data checkpoints on the 640 new-region pairs. '
    r'Obs./Cam./Tis.\ are observed, physical camera and tissue residual flow EPE (px); '
    r'$\|s\|_2$ is the predicted 3D displacement magnitude (mm) against a reference mean of 1.327\,mm; '
    r'Dir.\ is the mean displacement-direction error (deg); Depth is source-valid RMSE (mm). '
    r'Zero-flow and zero-displacement references are recomputed on identical visible domains; '
    r'the zero-depth reference uses zero displacement from the source camera.}',
    r'\label{tab:correcteddense}', r'\footnotesize', r'\setlength{\tabcolsep}{2.6pt}',
    r'\begin{tabular}{@{}lrrrrrrr@{}}', r'\toprule',
    r'Checkpoint & Obs. & Cam. & Tis. & $\|s\|_2$ MAE & $\overline{\|s\|_2}$ & Dir. & Depth \\', r'\midrule',
]
dense_rows = {}
for name in STAGES:
    p = CLOUD / 'corrected_evaluation' / STAGES[name][0] / 'dense_results.json'
    if not p.exists():
        continue
    d = json.loads(p.read_text())
    m = d['groups']['all']['metrics']
    vals = [m[k]['value'] if k in m and m[k].get('value') is not None else None for k in dkeys]
    zvals = [m[k]['value'] if k and k in m and m[k].get('value') is not None else None for k in zkeys]
    dense_rows[name] = {'model': vals, 'zero': zvals}
    dlines.append(f'{label[name]} & {dense_cells(vals)} \\\\')
zrow = dense_rows.get('source1000', {}).get('zero')
if zrow:
    dlines.append(f'Zero reference & {dense_cells(zrow)} \\\\')
dlines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(OUT / 'corrected_dense_table.tex').write_text('\n'.join(dlines) + '\n', encoding='utf8')
summary['dense']['new40'] = dense_rows

# ---------------- Endo3R existing100 ----------------
e = json.loads((CLOUD / 'endo3r_existing100' / 'results.json').read_text())
seqs = e['sequences']
both = [s['rpe_r'] for i, s in seqs.items() if i.split('__')[-1] == 'both']
cam = [s['rpe_r'] for i, s in seqs.items() if i.split('__')[-1] == 'camera_only']
tis = [s['rpe_r'] for i, s in seqs.items() if i.split('__')[-1] == 'tissue_only']
rr = [s['rotation_ratio'] for i, s in seqs.items()
      if i.split('__')[-1] in ('both', 'camera_only') and s.get('rotation_ratio') is not None]
summary['endo3r_existing100'] = {
    'all': st.mean([s['rpe_r'] for s in seqs.values()]),
    'moving': st.mean(both + cam), 'fixed': st.mean(tis), 'ratio_pct': st.mean(rr),
    'coupled': st.mean(both), 'camera_only': st.mean(cam), 'n': len(seqs),
}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
print(json.dumps(summary['endo3r_existing100'], indent=1))
print('pose stages captured:', list(summary['pose']))
print('dense checkpoints captured:', list(dense_rows))
