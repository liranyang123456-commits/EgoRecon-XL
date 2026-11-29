"""Read-only audit of Endo3R against the six frozen matched-input variants.

Writes JSON and LaTeX fragments only. Model execution and manuscript edits are
outside this script. A smoke/subset manifest cannot pass the full-design gate.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

PRIOR_METHODS = ('original', 'control', 'repaired', 'vggt', 'streamvggt', 'reloc3r512')
LABELS = {'identity': 'Identity', 'original': 'XL original (legacy)',
          'control': 'XL control (legacy)', 'repaired': 'XL repaired (legacy)',
          'vggt': 'VGGT-1B', 'streamvggt': 'StreamVGGT',
          'reloc3r512': 'Reloc3r-512', 'endo3r': 'Endo3R'}
EPS = 1e-7
SEED = 20261122
EXPECTED_ENDO3R = '0e21883b193575f1bc444715a0738bff85a7e152130e7e43e3427fec0943bd2d'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def same(actual, expected, label, tolerance=1e-8):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    if a.shape != b.shape or not np.allclose(a, b, atol=tolerance, rtol=1e-8, equal_nan=True):
        raise ValueError('Mismatch: ' + label)


def child(directory, name):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError('Result file escapes its input directory')
    return path


def require_full_design(manifest, scope):
    records = manifest['sequences']
    expected = {'new40': (40, 16), 'existing100': (100, 63)}[scope]
    if manifest.get('failures') or manifest.get('failed_sequence_count', 0):
        raise ValueError('Input manifest itself contains failures')
    if len(records) != expected[0] or any(len(r['frame_ids']) != expected[1] + 1 for r in records.values()):
        raise ValueError('Not the full frozen design; smoke/subset runs are never benchmarks')
    for sid, row in records.items():
        ids = list(range(0, expected[1] * 16 + 1, 16))
        if row['frame_ids'] != ids or len(row['rgb_sha256']) != len(ids):
            raise ValueError('Native stride-16 frame/hash coverage differs: ' + sid)
        same(row['timestamps_seconds'], np.asarray(ids) / 30, sid + ' timestamps', 1e-12)
    return records


def verify_external_journal(directory, row, record, plan_windows):
    """Audit actual IDs/times and frozen ownership, including failed windows."""
    expected, _ = plan_windows(len(record['frame_ids']) - 1, 8, 'all_nonoverlap8_plus_tail')
    if not row.get('windows_file'):
        if row.get('status') == 'complete':
            raise ValueError('Complete nine-frame output lacks window journal')
        return {'verified_windows': 0}
    path = child(directory, row['windows_file'])
    if not path.exists() and row.get('status') != 'complete':
        return {'verified_windows': 0, 'journal_unavailable_for_failed_sequence': True}
    entries = read(path)['windows']
    saved = None
    if row.get('pose_file') and child(directory, row['pose_file']).exists():
        with np.load(child(directory, row['pose_file']), allow_pickle=False) as data:
            saved = np.asarray(data['relative'], float)
    if len(entries) > len(expected) or (row.get('status') == 'complete' and len(entries) != len(expected)):
        raise ValueError('Journal window count differs from frozen plan')
    for entry, window in zip(entries, expected):
        ids = window['pair_indices'] + [window['pair_indices'][-1] + 1]
        if entry.get('window_id', window['window_id']) != window['window_id'] or entry['frame_indices'] != ids:
            raise ValueError('Window context/order changed')
        if entry['owned_pairs'] != window['owned_pair_indices']:
            raise ValueError('First-window ownership changed')
        if entry['source_frame_ids'] != [record['frame_ids'][i] for i in ids]:
            raise ValueError('Actual window frame IDs differ')
        same(entry['timestamps_seconds'], [record['timestamps_seconds'][i] for i in ids], 'window timestamps', 1e-12)
        if saved is not None and 'relative' in entry:
            local = np.array([np.full((4, 4), np.nan) if x is None else x for x in entry['relative']], float)
            owners = np.asarray(window['owned_pair_indices'])
            same(saved[owners], local[owners-window['start_pair']], 'saved owned window predictions')
    return {'verified_windows': len(entries), 'journal_sha256': sha(path)}


def prior_results(args, manifest_path, manifest, records):
    """Replay the existing source/pose audits rather than trusting display tables."""
    from aggregate_new_validation import validate_design, load_run, audited_rows, same_input
    from native_cycle_core import plan_windows
    root = args.validation_root
    if args.scope == 'new40':
        protocol_path = args.protocol or root / 'independent_validation_protocol.json'
        protocol = read(protocol_path)
        validate_design(manifest, protocol, sha(protocol_path))
        prior = args.prior_root or root / 'new_mesh_results_v3/new_mesh_pose_v3'
        verified = read(prior / 'original/verified_manifest.json')['sequences']
        references = {sid: same_input(rec, verified[sid]) for sid, rec in records.items()}
        methods, audits = {}, {}
        for method in PRIOR_METHODS:
            directory = prior / method
            run = load_run(method, directory, sha(manifest_path), protocol)
            methods[method] = audited_rows(method, run, records, references)
            journals = {}
            for sid, row in methods[method].items():
                if method in ('vggt', 'streamvggt'):
                    journals[sid] = verify_external_journal(directory, row, records[sid], plan_windows)
                elif method in ('original', 'control', 'repaired') and row.get('status') == 'complete':
                    expected, _ = plan_windows(len(records[sid]['frame_ids']) - 1, 8, 'all_nonoverlap8_plus_tail')
                    if row['window_plan'] != expected:
                        raise ValueError('XL frozen nine-frame plan changed')
                elif method == 'reloc3r512' and row.get('status') == 'complete':
                    entries = read(child(directory, row['pairs_file']))['pairs']
                    if len(entries) != len(records[sid]['frame_ids']) - 1:
                        raise ValueError('Reloc3r pair journal count differs')
                    for i, entry in enumerate(entries):
                        if entry['pair_index'] != i or entry['source_frame_ids'] != records[sid]['frame_ids'][i:i+2]:
                            raise ValueError('Reloc3r pair frames differ')
                        same(entry['timestamps_seconds'], records[sid]['timestamps_seconds'][i:i+2], 'pair times', 1e-12)
            files = {p.name: sha(p) for p in directory.glob('*.json')}
            audits[method] = {'input_directory': str(directory), 'json_sha256': files,
                              'provenance': run['provenance'], 'journal_audit': journals}
        return methods, references, [], audits
    from summarize_external_full_native import bridge_inputs, xl_rows, external_rows
    from summarize_native_pose import native_trajectory_groups
    prior = args.prior_root or root / 'external_full_native_results'
    xl_root = args.xl_root or root / 'native_pose_full_duration'
    cycle_path = xl_root / 'native_manifest.json'
    cycle = read(cycle_path)
    bridge_path = prior / 'full_native_external_bridge_audit.json'
    bridge_inputs(manifest, cycle, read(bridge_path), sha(manifest_path), sha(cycle_path))
    groups, references = native_trajectory_groups(cycle,
        read(root.parent / 'evidence/test_independence_audit.json'), root / 'remote_source')
    methods, audits = xl_rows(xl_root, cycle)
    plan_path = prior / 'external_full_native_plan.json'
    plan = read(plan_path)
    if plan['manifest_sha256'] != sha(manifest_path):
        raise ValueError('Prior frozen execution plan manifest differs')
    for method in ('vggt', 'streamvggt', 'reloc3r512'):
        directory = prior / ('external_full_native_' + ('reloc3r' if method == 'reloc3r512' else method))
        methods[method], audits[method] = external_rows(method, directory, manifest,
            sha(manifest_path), plan, references)
    audits['bridge'] = {'native_manifest_sha256': sha(cycle_path), 'receipt_sha256': sha(bridge_path),
                       'execution_plan_sha256': sha(plan_path)}
    return methods, references, groups, audits


def load_endo(directory, records, references, manifest_hash, adapter_dir):
    from aggregate_new_validation import same_input
    from evaluate_pose_manifest import angles, so3
    from native_cycle_core import plan_windows
    sys.path.insert(0, str(adapter_dir))
    from endo3r_pose_adapter import strict_pair_summary
    report = read(directory / 'results.json')
    prov = report['provenance']
    if prov.get('manifest_sha256') != manifest_hash or prov.get('context_frames') != 9 or prov.get('method') != 'Endo3R':
        raise ValueError('Endo3R is not the full matched nine-frame manifest run')
    if prov.get('weights', {}).get('endo3r', {}).get('sha256') != EXPECTED_ENDO3R:
        raise ValueError('Endo3R checkpoint differs from frozen uploaded weights')
    for key, name in [('runner_sha256', 'evaluate_endo3r_matched.py'), ('adapter_sha256', 'endo3r_pose_adapter.py')]:
        if prov.get(key) != sha(adapter_dir / name):
            raise ValueError('Endo3R evaluator identity differs: ' + name)
    if set(report['sequences']) - set(records):
        raise ValueError('Unplanned Endo3R sequence')
    verified = read(directory / 'verified_manifest.json')['sequences']
    output, audits = {}, {}
    for sid, rec in records.items():
        row = report['sequences'].get(sid)
        if row is None:
            output[sid] = {'status': 'missing', 'successful_pairs': 0}
            continue
        if sid not in verified:
            if row.get('status') == 'complete' or row.get('successful_pairs', 0):
                raise ValueError('Successful Endo3R predictions lack verified input')
            output[sid] = {**row, 'successful_pairs': 0}
            continue
        gt = same_input(rec, verified[sid])
        # Old references may use the original reflected world gauge. Relatives
        # must match; absolute C2W matrices need not share that gauge.
        same(np.linalg.inv(gt[1:]) @ gt[:-1],
             np.linalg.inv(references[sid][1:]) @ references[sid][:-1], sid + ' GT relatives')
        audits[sid] = verify_external_journal(directory, row, rec, plan_windows)
        if not row.get('pose_file'):
            if row.get('status') == 'complete' or row.get('successful_pairs', 0):
                raise ValueError('Successful Endo3R pose file missing')
            output[sid] = row
            continue
        pose_path = child(directory, row['pose_file'])
        with np.load(pose_path, allow_pickle=False) as data:
            relative = np.asarray(data['relative'], float)
        score = strict_pair_summary(gt, relative, angles, so3)
        if score['successful_pairs'] != row.get('successful_pairs'):
            raise ValueError('Endo3R successful pair denominator does not replay')
        for key in ('rpe_r', 'rotation_ratio', 'gt_rotation_degrees', 'pred_rotation_degrees',
                    'pair_rotation_error', 'pair_gt_rotation', 'pair_pred_rotation'):
            if key in row:
                same(row[key], score[key], sid + ' stored ' + key)
        if row.get('status') == 'complete' and score['failed_pairs']:
            raise ValueError('Complete sequence contains failed pose predictions')
        output[sid] = {**row, **score, 'status': row['status']}
        audits[sid]['pose_sha256'] = sha(pose_path)
    den = report['denominators']
    expected = {'expected_sequences': len(records),
                'expected_owned_pairs': sum(len(r['frame_ids']) - 1 for r in records.values()),
                'expected_windows': sum(len(plan_windows(len(r['frame_ids']) - 1, 8)[0]) for r in records.values())}
    actual = {'successful_sequences': sum(r['status'] == 'complete' for r in output.values()),
              'successful_owned_pairs': sum(r.get('successful_pairs', 0) for r in output.values()),
              'successful_windows': sum(r.get('successful_windows', 0) for r in output.values())}
    for key, value in {**expected, **actual}.items():
        if den.get(key) != value:
            raise ValueError('Endo3R report denominator differs: ' + key)
    if report['status'] == 'complete' and actual['successful_sequences'] != len(records):
        raise ValueError('Endo3R complete status contradicts sequence coverage')
    return output, {'reported_status': report['status'], 'denominators': den,
        'provenance': prov, 'results_sha256': sha(directory / 'results.json'),
        'verified_manifest_sha256': sha(directory / 'verified_manifest.json'), 'sequence_audit': audits}


def identity_rows(references):
    from evaluate_external_native_pose import score_rotation_only
    return {sid: {**score_rotation_only(gt, np.repeat(np.eye(4)[None], len(gt)-1, axis=0)),
                  'status': 'complete'} for sid, gt in references.items()}


def make_groups(records, references, trajectory_groups):
    groups = {'all': sorted(records), 'motion:moving': [], 'motion:fixed': []}
    for sid, rec in records.items():
        gt = references[sid]
        moving = not np.allclose(gt, gt[:1], atol=1e-8, rtol=0)
        groups['motion:' + ('moving' if moving else 'fixed')].append(sid)
        for field, name in [('mesh_id', 'region'), ('condition', 'condition'),
                            ('camera_program_id', 'configured_camera_program'), ('tissue_program_id', 'tissue_program')]:
            groups.setdefault(name + ':' + str(rec.get(field, 'unspecified')), []).append(sid)
    for group in trajectory_groups:
        groups['verified_full_camera_trajectory:' + group['id']] = group['members']
    return {key: sorted(value) for key, value in groups.items()}


def metric_mean(rows, members, metric, eligible=None):
    eligible = members if eligible is None else [s for s in members if s in eligible]
    values = [float(rows[s][metric]) for s in eligible if rows.get(s, {}).get('status') == 'complete'
              and rows[s].get(metric) is not None and np.isfinite(rows[s][metric])]
    return {'mean': float(np.mean(values)) if values and len(values) == len(eligible) else None,
            'diagnostic_complete_subset_mean': float(np.mean(values)) if values else None,
            'expected_eligible_sequences': len(eligible), 'valid_sequences': len(values),
            'failed_or_missing_eligible_sequences': len(eligible)-len(values),
            'structurally_ineligible_sequences': len(members)-len(eligible)}


def summarize_group(rows, members, records, identity):
    complete = [s for s in members if rows.get(s, {}).get('status') == 'complete']
    successes = sum(len(records[s]['frame_ids'])-1 if s in complete else rows.get(s, {}).get('successful_pairs', 0) for s in members)
    eligible = {s for s in members if identity[s]['gt_rotation_degrees'] > EPS}
    return {'expected_sequences': len(members), 'complete_sequences': len(complete),
        'failed_or_missing_sequences': len(members)-len(complete),
        'expected_unique_pairs': sum(len(records[s]['frame_ids'])-1 for s in members),
        'successful_unique_pairs': successes,
        'pairs_in_complete_sequences': sum(len(records[s]['frame_ids'])-1 for s in complete),
        'metrics': {key: metric_mean(rows, members, key, eligible if key == 'rotation_ratio' else None)
                    for key in ('rpe_r', 'pred_rotation_degrees', 'gt_rotation_degrees', 'rotation_ratio')}}


def equal_program_summary(methods, groups, trajectory_groups):
    if trajectory_groups:
        programs = {g['id']: g['members'] for g in trajectory_groups if g['kind'] == 'moving'}
        basis = 'six verified full moving camera trajectories; distinct from four rotation-trace classes'
    else:
        moving = set(groups['motion:moving'])
        programs = {key: [s for s in ids if s in moving] for key, ids in groups.items()
                    if key.startswith('configured_camera_program:') and any(s in moving for s in ids)}
        basis = 'six prescribed moving camera programs, pooled across the two regional meshes and tissue conditions'
    if len(programs) != 6:
        raise ValueError('Expected six moving camera programs')
    output = {}
    for method, rows in methods.items():
        values = {key: metric_mean(rows, ids, 'rpe_r') for key, ids in programs.items()}
        complete = [v['mean'] for v in values.values() if v['mean'] is not None]
        output[method] = {'rpe_r_degrees': float(np.mean(complete)) if len(complete) == len(programs) else None,
                         'expected_programs': len(programs), 'complete_programs': len(complete), 'per_program': values}
    return {'estimand': 'equal program weights after equal sequence weights within each program',
            'program_basis': basis, 'programs': programs, 'methods': output}


def tissue_interventions(methods, records, references):
    pairs = []
    for sid, record in records.items():
        if record.get('condition') != 'both':
            continue
        control = record.get('counterfactual_camera_only_sequence') or record['scene_id'] + '__camera_only'
        base = records[control]
        if base.get('condition') != 'camera_only':
            raise ValueError('Tissue intervention lacks camera-only control')
        for field in ('frame_ids', 'timestamps_seconds', 'intrinsic'):
            if record[field] != base[field]:
                raise ValueError('Tissue intervention changes camera input contract: ' + field)
        same(references[sid], references[control], 'tissue intervention camera trace', 1e-10)
        pairs.append({'coupled': sid, 'camera_only': control,
                      'identical_rgb': record['rgb_sha256'] == base['rgb_sha256']})
    controls = sorted({p['camera_only'] for p in pairs})
    output = {}
    for method, rows in methods.items():
        deltas = {p['coupled']: float(rows[p['coupled']]['rpe_r']-rows[p['camera_only']]['rpe_r']) for p in pairs
            if rows.get(p['coupled'], {}).get('status') == rows.get(p['camera_only'], {}).get('status') == 'complete'}
        by_control = {}
        for control in controls:
            ids = [p['coupled'] for p in pairs if p['camera_only'] == control]
            by_control[control] = float(np.mean([deltas[s] for s in ids])) if all(s in deltas for s in ids) else None
        output[method] = {'expected_contrasts': len(pairs), 'complete_contrasts': len(deltas),
            'coupled_minus_camera_rpe_r': float(np.mean(list(deltas.values()))) if len(deltas) == len(pairs) else None,
            'equal_control_mean_rpe_delta': float(np.mean(list(by_control.values()))) if all(x is not None for x in by_control.values()) else None,
            'per_control_average': by_control, 'per_coupled_sequence_delta': deltas}
    return {'expected_paired_conditions': len(pairs), 'unique_camera_controls': len(controls),
            'pairs': pairs, 'methods': output,
            'interpretation': 'Descriptive tissue intervention at fixed GT camera trace, times and calibration; reused camera controls are not independent replicates. No patient or causal architecture inference.'}


def paired_bootstrap(first, second, members, key, draws=10000, seed=SEED):
    """Descriptive fixed-design sequence resampling, never patient inference."""
    deltas = {s: float(first[s]['rpe_r']-second[s]['rpe_r']) for s in members
        if first.get(s, {}).get('status') == second.get(s, {}).get('status') == 'complete'
        and first[s].get('rpe_r') is not None and second[s].get('rpe_r') is not None
        and np.isfinite(first[s]['rpe_r']) and np.isfinite(second[s]['rpe_r'])}
    values = np.array(list(deltas.values()), float)
    full = len(values) == len(members) and bool(len(values))
    interval = None
    specific_seed = (seed + int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)) % 2**32
    if full and len(values) > 1:
        rng = np.random.default_rng(specific_seed)
        resampled = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
        interval = np.quantile(resampled, [.025, .975]).tolist()
    return {'expected_matched_sequences': len(members), 'complete_matched_sequences': len(values),
        'mean_difference_degrees': float(values.mean()) if full else None,
        'diagnostic_complete_subset_difference': float(values.mean()) if len(values) else None,
        'lower_error_sequences': int((values < -1e-12).sum()),
        'higher_error_sequences': int((values > 1e-12).sum()), 'tied_sequences': int((abs(values) <= 1e-12).sum()),
        'descriptive_sequence_resampling_interval_95': interval,
        'resampling_unit': 'whole sequence, paired across methods', 'resamples': draws, 'seed': specific_seed,
        'interval_policy': 'withheld for any failed/missing eligible sequence or fewer than two sequences',
        'inference_limit': 'Fixed-design sensitivity only; sequences share anatomy, camera traces and controls. This is not a patient/population confidence interval, significance test or independent-seed inference.',
        'per_sequence_difference': deltas}


def tables(result, output):
    def fmt(value, digits=4):
        return '--' if value is None else f'{value:.{digits}f}'
    methods = result['method_order']
    g = result['group_results']
    lines = [r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
             r'Method & Complete & All & Moving & Fixed & Mag. (\%) \\', r'\midrule']
    for method in methods:
        all_row = g['all']['methods'][method]
        ratio = g['motion:moving']['methods'][method]['metrics']['rotation_ratio']['mean']
        values = [LABELS[method], str(all_row['complete_sequences'])+'/'+str(all_row['expected_sequences'])]
        values += [fmt(g[k]['methods'][method]['metrics']['rpe_r']['mean']) for k in ('all', 'motion:moving', 'motion:fixed')]
        values += [fmt(None if ratio is None else ratio*100, 1)]
        lines.append(' & '.join(values) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (output / 'matched_rotation_table.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    caption = (f"Matched rotation comparison on {result['scope']}: {len(result['sequence_ids'])} sequences and "
        f"{result['expected_unique_pairs']} unique stride-16 pairs per method. RPE-r is in degrees; means weight sequences equally. "
        "Complete reports successful sequences over the full design; missing or failed values are not omitted from primary means. "
        "Mag. is the mean per-sequence predicted/reference rotation magnitude on eligible moving sequences. "
        "XL original/control/repaired are earlier checkpoints trained with legacy targets, not the corrected-coordinate retraining. "
        "Reloc3r uses two frames; the other learned methods use matched nine-frame windows. Method-native preprocessing differs. "
        "External translation and ATE are withheld. The two test protocols are reported separately.")
    (output / 'matched_rotation_caption.tex').write_text(caption+'\n', encoding='utf-8')
    if 'endo3r' in methods:
        lines = [r'\begin{tabular}{@{}lrrr@{}}', r'\toprule',
                 r'Comparator & $\Delta$ all & $\Delta$ moving & $\Delta$ fixed \\', r'\midrule']
        for method in methods:
            if method == 'endo3r':
                continue
            contrast = result['paired_endo_contrasts'][method]
            lines.append(' & '.join([LABELS[method]] + [fmt(contrast[k]['mean_difference_degrees'])
                for k in ('all', 'motion:moving', 'motion:fixed')]) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}']
        (output / 'matched_endo_contrasts.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        (output / 'matched_endo_contrasts_caption.tex').write_text(
            'Paired RPE-r differences (degrees), Endo3R minus comparator; negative values favor Endo3R. '
            'Whole sequences are paired on verified identical raw inputs. Descriptive sequence-resampling intervals '
            'are recorded in the audit JSON only and do not support independent-patient or causal claims.\n', encoding='utf-8')


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', choices=['new40', 'existing100'], required=True)
    p.add_argument('--validation-root', type=Path, default=here.parents[1] / 'mia-validation-20261121/validation')
    p.add_argument('--manifest', type=Path)
    p.add_argument('--protocol', type=Path)
    p.add_argument('--prior-root', type=Path)
    p.add_argument('--xl-root', type=Path)
    p.add_argument('--endo-root', type=Path)
    p.add_argument('--endo-adapter-dir', type=Path, default=here.parent / 'endo3r')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bootstrap-draws', type=int, default=10000)
    p.add_argument('--audit-priors-only', action='store_true', help='No Endo3R rows or comparisons; validates existing full-design files only')
    args = p.parse_args()
    if args.bootstrap_draws < 1000:
        p.error('Use at least 1000 descriptive resamples')
    args.validation_root = args.validation_root.resolve()
    args.endo_adapter_dir = args.endo_adapter_dir.resolve()
    args.output = args.output.resolve()
    sys.path.insert(0, str(args.validation_root))
    manifest_path = args.manifest or args.validation_root / (
        'new_mesh_results_v3/new_mesh_eval_v3/pose_manifest.json' if args.scope == 'new40' else 'full_native_external_manifest.json')
    manifest = read(manifest_path)
    records = require_full_design(manifest, args.scope)
    methods, references, trajectory_groups, audits = prior_results(args, manifest_path, manifest, records)
    identity = identity_rows(references)
    methods = {'identity': identity, **methods}
    endo_root = None
    if not args.audit_priors_only:
        endo_root = args.endo_root or here.parent / 'endo3r_results' / args.scope
        methods['endo3r'], audits['endo3r'] = load_endo(endo_root.resolve(), records, references,
            sha(manifest_path), args.endo_adapter_dir)
    groups = make_groups(records, references, trajectory_groups)
    expected_motion = (36, 4) if args.scope == 'new40' else (66, 34)
    if (len(groups['motion:moving']), len(groups['motion:fixed'])) != expected_motion:
        raise ValueError('Verified moving/fixed design strata changed')
    order = ['identity', *PRIOR_METHODS] + (['endo3r'] if 'endo3r' in methods else [])
    for method, rows in methods.items():
        for sid, row in rows.items():
            if row.get('status') == 'complete':
                same(row['pair_gt_rotation'], identity[sid]['pair_gt_rotation'], 'cross-method GT ' + method + '/' + sid)
    result = {'schema': 'matched-endo-rotation-audit-v1', 'scope': args.scope,
        'status': 'prior_audit_only_not_endo_benchmark' if args.audit_priors_only else
            ('complete' if all(r.get('status') == 'complete' for rows in methods.values() for r in rows.values()) else 'incomplete'),
        'manifest_sha256': sha(manifest_path), 'analyzer_sha256': sha(__file__),
        'reused_auditor_sha256': {name: sha(args.validation_root / name) for name in (
            'aggregate_new_validation.py', 'summarize_external_full_native.py', 'summarize_native_pose.py',
            'evaluate_pose_manifest.py', 'evaluate_external_native_pose.py', 'native_cycle_core.py')},
        'sequence_ids': sorted(records), 'expected_unique_pairs': sum(len(r['frame_ids'])-1 for r in records.values()),
        'method_order': order, 'audit': audits, 'groups': groups,
        'group_results': {name: {'sequence_ids': ids, 'methods': {
            m: summarize_group(methods[m], ids, records, identity) for m in order}} for name, ids in groups.items()},
        'per_sequence': methods, 'paired_endo_contrasts': {},
        'equal_moving_camera_programs': equal_program_summary(methods, groups, trajectory_groups),
        'matched_tissue_interventions': tissue_interventions(methods, records, references),
        'caveats': [
            'All values are pose-only. No invalid legacy dense label result is imported.',
            'Two new regional meshes share the c2 source colon; existing100 has one regional mesh. No independent-patient generalization.',
            'Original/control/repaired are prior legacy-target checkpoints, not the new corrected-coordinate training.',
            'Six matched prior variants only; sparse24 MonST3R/Omega and other unmatched reports cannot be appended.',
            'Nine-frame context for XL/VGGT/StreamVGGT/Endo3R, two-frame Reloc3r; preprocessing differs by official method.',
            'StreamVGGT resets cache per window. This comparison cannot isolate streaming or attention as a causal factor.',
            'Raw configured camera-program IDs can include frozen-camera conditions; verified motion and trajectory groups are separately reported.',
            'Existing100 has six full moving camera trajectories sharing four rotation traces; repeated sequence variants are dependent.',
            'Sequence bootstrap is descriptive sensitivity for this fixed design only, not a patient/population CI; no frame bootstrap or p-values.',
            'New40 shares camera-only controls across tissue waveforms; no independent-control or broad physiological-cycle claim.',
            'Fixed-camera rotation ratios are structurally undefined and excluded explicitly, not treated as failed runs.',
            'Primary full-group means and intervals are withheld whenever an eligible sequence fails or is missing.',
            'External translation/path/ATE withheld due uncalibrated and window-dependent gauge.',
        ]}
    if 'endo3r' in methods:
        result['paired_endo_contrasts'] = {m: {name: paired_bootstrap(methods['endo3r'], methods[m], ids,
            args.scope+'/'+m+'/'+name, args.bootstrap_draws) for name, ids in groups.items()} for m in order if m != 'endo3r'}
    # Refuse to write over any input subtree.
    inputs = [args.validation_root, args.endo_adapter_dir]
    inputs += [path.resolve() for path in (endo_root, args.prior_root, args.xl_root) if path is not None]
    if any(args.output == path or args.output.is_relative_to(path) for path in inputs):
        raise ValueError('Output must be separate from frozen inputs')
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / 'matched_results.json', result)
    tables(result, args.output)
    print(json.dumps({'status': result['status'], 'scope': args.scope, 'output': str(args.output),
                      'methods': order, 'sequences': len(records), 'unique_pairs': result['expected_unique_pairs']}))


if __name__ == '__main__':
    main()
