"""Aggregate the four newly scored ablation checkpoints into the paper table.

Reads the matched9 reports downloaded from
cloud-results/20261122-ablation-eval/evaluation/{tag}.json and computes the same
sequence-unweighted group means as tab:noscene (all 100 / moving 66 / fixed 34,
rotation-magnitude ratio over moving sequences).
"""
import json
import statistics as st
from pathlib import Path

WS = Path(__file__).resolve().parents[4]
SRC = WS / 'cloud-results/20261122-ablation-eval/evaluation'
OUT = WS / 'output/pdf/mia-retraining-20261121/paper/validation/corrected_retraining'

TAGS = {
    'no_tissue105k_matched9': ('No tissue loss', 'ablation_no_tissue/checkpoint_step0105000.pt'),
    'solver1_105k_matched9': ('Solver steps 1', 'ablation_solver1/checkpoint_step0105000.pt'),
    'clip2_105k_matched9': ('Clip length 2', 'ablation_clip2/checkpoint_step0105000.pt'),
    'short_teacher15k_matched9': ('Short teacher', 'ablation_short_teacher/checkpoint_step0015000.pt'),
}

rows, summary = [], {}
for tag, (label, ckpt) in TAGS.items():
    p = SRC / f'{tag}.json'
    if not p.exists():
        print('MISSING', tag)
        continue
    d = json.loads(p.read_text())
    keys = sorted(d)
    assert len(keys) == 100
    mov = [k for k in keys if not k.endswith('__tissue_only')]
    fix = [k for k in keys if k.endswith('__tissue_only')]
    r = {
        'all': st.mean(d[k]['rpe_r'] for k in keys),
        'moving': st.mean(d[k]['rpe_r'] for k in mov),
        'fixed': st.mean(d[k]['rpe_r'] for k in fix),
        'ratio_pct': 100 * st.mean(d[k]['rotation_ratio'] for k in mov),
        'pred_rot': st.mean(d[k]['pred_rotation_degrees'] for k in mov),
        'gt_rot': st.mean(d[k]['gt_rotation_degrees'] for k in mov),
    }
    summary[tag] = r
    rows.append((label, r))

prov = {}
for tag in TAGS:
    pp = SRC / f'{tag}_provenance.json'
    if pp.exists():
        prov[tag] = json.loads(pp.read_text())

lines = [
    r'\begin{table}[!htbp]', r'\centering\footnotesize',
    r'\setlength{\tabcolsep}{4pt}',
    r'\caption{Additional single-run training variants under the sparse 24-image, '
    r'nine-frame-window protocol (100 sequences, 2300 pairs), scored identically to '
    r'Table~\ref{tab:noscene}. Each 105k variant resumes the original 100k checkpoint and adds '
    r'2500 optimizer updates on the legacy training cache: tissue loss multiplied by zero, one '
    r'solver step instead of two, or clip length two instead of eight. The short-teacher variant '
    r'resumes the original 5k checkpoint with ground-truth depth ending at step 10000 and is '
    r'scored at step 15000. Single runs without independent seeds; training duration confounds '
    r'each loss or configuration change. RPE-r in degrees.}',
    r'\label{tab:ablvariants}',
    r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
    r'Variant & All 100 & Moving 66 & Fixed 34 & Mag.\ (\%)\\', r'\midrule',
    r'Original 100k & 0.171 & 0.255 & 0.008 & 4.2\\',
    r'No scene v1, 105k & 0.176 & 0.260 & 0.015 & 4.4\\',
    r'No scene v2, 105k & 0.171 & 0.253 & 0.012 & 5.4\\',
]
for label, r in rows:
    lines.append(f"{label} & {r['all']:.3f} & {r['moving']:.3f} & {r['fixed']:.3f} & {r['ratio_pct']:.1f}\\\\")
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'ablation_variants_table.tex').write_text('\n'.join(lines) + '\n', encoding='utf8')
(OUT / 'ablation_variants_summary.json').write_text(
    json.dumps({'results': summary, 'provenance': {k: {
        'checkpoint': v.get('checkpoint'), 'checkpoint_sha256': v.get('checkpoint_sha256'),
        'seconds': v.get('seconds'), 'sequences': v.get('sequences')} for k, v in prov.items()}},
        indent=2), encoding='utf8')
for label, r in rows:
    print(f"{label:16s} all={r['all']:.4f} mov={r['moving']:.4f} fix={r['fixed']:.4f} "
          f"ratio={r['ratio_pct']:.1f}% pred/gt={r['pred_rot']:.4f}/{r['gt_rot']:.4f}")
