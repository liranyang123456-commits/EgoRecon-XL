"""Summarize completed matched native-pose runs; never merge sparse24 rankings.

All six pre-existing moving full-trajectory groups receive equal weight in the
program summary. Sequence means and program means remain separate estimands.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from native_cycle_core import digest_json, sha256_file, write_json, macro_metric

RPE = 'rpe_rotation_degrees'
TRANSLATION = 'translation_error_mm'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def value(record, metric):
    return record.get('metrics', {}).get(metric, {}).get('value')

def mean_complete(values):
    result = macro_metric(values)
    return {'value': result['value'], 'finite_subset_value': result['finite_subset_value'],
            'n_expected': result['sequences_expected'], 'n_valid': result['sequences_valid']}

def difference(a, b):
    return a - b if a is not None and b is not None else None

def numeric(value, digits=4):
    return '--' if value is None else f'{value:.{digits}f}'

def signs(values):
    finite = [v for v in values if v is not None]
    return {'n_expected': len(values), 'n_valid': len(finite), 'improved': sum(v < -1e-12 for v in finite),
            'worse': sum(v > 1e-12 for v in finite), 'tied': sum(abs(v) <= 1e-12 for v in finite)}

def native_trajectory_groups(manifest, legacy_audit, snapshot):
    """Verify group membership using every native GT time, not method outputs."""
    groups = legacy_audit['exact_full_camera_trajectory_groups']
    members = [s for g in groups for s in g['members']]
    if len(members) != len(set(members)) or set(members) != set(manifest['sequences']):
        raise ValueError('predefined trajectory groups do not partition native sequence set')
    scripts = Path(snapshot) / 'workspace/scripts'
    sys.path.insert(0, str(scripts.resolve()))
    from prepare_expanded_simulation import camera_trajectory
    references = {}
    common_ids = None
    for sid, sequence in manifest['sequences'].items():
        md = sequence['metadata']; pairs = sequence['pairs']
        ids = [p['frame_ids'][0] for p in pairs] + [pairs[-1]['frame_ids'][1]]
        if len(pairs) != 63 or ids != list(range(0, 1009, 16)):
            raise ValueError('this summarizer is frozen to existing63-pair/64-image protocol')
        if common_ids is None:
            common_ids = ids
        if ids != common_ids or md['fps'] != 30:
            raise ValueError('unmatched native times')
        for pair in pairs:
            if pair['timestamp_seconds'] != [f / md['fps'] for f in pair['frame_ids']]:
                raise ValueError('pair timestamps disagree with verified FPS')
        expected_hash = md['metadata_provenance']['deformation_generator_sha256']
        if sha256_file(scripts / 'prepare_expanded_simulation.py') != expected_hash:
            raise ValueError('different frozen camera generator source')
        if not md['metadata_provenance']['camera_trajectory_crosschecked_against_every_native_pair']:
            raise ValueError('native saved-pose/source contract audit required')
        trace = camera_trajectory({'camera': md['camera_program_parameters']}, md['raw_frame_count'], md['fps'])
        if md['version'] in ('tissue_only', 'static_static'):
            trace = np.repeat(trace[:1], len(trace), axis=0)
        references[sid] = trace[ids]
    output = []
    for group in groups:
        representative = references[group['members'][0]]
        residual = max(float(np.abs(references[s] - representative).max()) for s in group['members'])
        if residual > 1e-10:
            raise ValueError('legacy group membership splits under native full-duration GT')
        output.append({'id': group['id'], 'kind': group['kind'], 'members': group['members'],
                       'n_sequences': len(group['members']), 'condition_counts': group['condition_counts'],
                       'native_full_trajectory_sha256_rounded12': digest_json(np.round(representative, 12).tolist()),
                       'max_within_group_reference_residual': residual,
                       'native_rotation_signature_rounded12': digest_json(np.round(representative[:, :3, :3], 12).tolist())})
    if len([g for g in output if g['kind'] == 'moving']) != 6 or len([g for g in output if g['kind'] == 'fixed']) != 1:
        raise ValueError('expected all six moving groups and one fixed group')
    for i, first in enumerate(output):
        for second in output[i + 1:]:
            if np.allclose(references[first['members'][0]], references[second['members'][0]], rtol=0, atol=1e-10):
                raise ValueError('distinct predefined groups collapse under native GT')
    return output, references

def paired_interventions(comparison, manifest, tags, references, intrinsics=None):
    records = comparison['per_sequence']; pairs = []
    for sid in sorted(records):
        md = manifest['sequences'][sid]['metadata']
        if md['version'] != 'both':
            continue
        cam = md['scene_id'] + '__camera_only'
        if cam not in records:
            raise ValueError(f'coupled case lacks camera-only twin: {sid}')
        a, b = manifest['sequences'][cam], manifest['sequences'][sid]
        if [r['frame_ids'] for r in a['pairs']] != [r['frame_ids'] for r in b['pairs']]:
            raise ValueError('intervention frame mismatch')
        if [r['timestamp_seconds'] for r in a['pairs']] != [r['timestamp_seconds'] for r in b['pairs']]:
            raise ValueError('intervention time mismatch')
        if not np.allclose(references[cam], references[sid], rtol=0, atol=1e-10):
            raise ValueError('intervention GT camera mismatch')
        matched_K = None
        if intrinsics is not None:
            ka, kb = np.asarray(intrinsics[cam]), np.asarray(intrinsics[sid])
            matched_K = bool(np.array_equal(ka, kb))
            if not matched_K:
                raise ValueError('intervention intrinsics mismatch')
        rgb_a = [r['rgb_k_sha256'] for r in a['pairs']] + [a['pairs'][-1]['rgb_next_sha256']]
        rgb_b = [r['rgb_k_sha256'] for r in b['pairs']] + [b['pairs'][-1]['rgb_next_sha256']]
        pairs.append({'scene_id': md['scene_id'], 'camera_sequence': cam, 'coupled_sequence': sid,
                      'matching_intrinsics_verified': matched_K, 'all64_RGB_hashes_identical': rgb_a == rgb_b,
                      'models': {tag: {'camera_rpe': value(records[cam][tag], RPE), 'coupled_rpe': value(records[sid][tag], RPE),
                                      'coupled_minus_camera_rpe': difference(value(records[sid][tag], RPE), value(records[cam][tag], RPE))} for tag in tags}})
    if len(pairs) != 32:
        raise ValueError('expected all32 matched interventions; never select by outcome')
    return {'n_pairs': len(pairs), 'intrinsics_verified': intrinsics is not None,
            'publication_status': 'ready' if intrinsics is not None else 'pending_cross_twin_intrinsic_audit',
            'identical64_image_pairs': sum(r['all64_RGB_hashes_identical'] for r in pairs),
            'models': {tag: {'camera_mean': mean_complete([r['models'][tag]['camera_rpe'] for r in pairs]),
                             'coupled_mean': mean_complete([r['models'][tag]['coupled_rpe'] for r in pairs]),
                             'paired_difference': mean_complete([r['models'][tag]['coupled_minus_camera_rpe'] for r in pairs]),
                             'paired_signs': signs([r['models'][tag]['coupled_minus_camera_rpe'] for r in pairs])} for tag in tags},
            'pairs': pairs}

def summarize(comparison, manifest, legacy_audit, snapshot, tags, intrinsics=None):
    claimed = manifest['manifest_sha256']
    if digest_json({k: v for k, v in manifest.items() if k != 'manifest_sha256'}) != claimed:
        raise ValueError('manifest content hash mismatch')
    if comparison['manifest_sha256'] != claimed:
        raise ValueError('results and input manifest differ')
    if len(comparison['per_sequence']) != 100 or set(comparison['per_sequence']) != set(manifest['sequences']):
        raise ValueError('full100 expected sequence set required')
    for tag in tags:
        condition = comparison['conditions'][tag]
        if condition['status'] != 'complete' or condition['provenance']['evaluation_scope'] != 'pose_only':
            raise ValueError('only completed primary pose-only runs can enter this summary')
        for sid, conditions in comparison['per_sequence'].items():
            row = conditions[tag]
            if row['status'] != 'complete' or row['coverage']['unique_scored_pairs'] != 63 or not row['coverage']['entire_available_sequence']:
                raise ValueError(f'partial/missing native result: {tag}/{sid}')
    groups, references = native_trajectory_groups(manifest, legacy_audit, snapshot)
    rows = comparison['per_sequence']; original, control, repaired = tags
    for group in groups:
        selected = group['members']
        group['models'] = {tag: {'rpe_rotation_degrees': mean_complete([value(rows[s][tag], RPE) for s in selected]),
                                  'translation_error_mm': mean_complete([value(rows[s][tag], TRANSLATION) for s in selected]),
                                  'rotation_amplitude_ratio': mean_complete([rows[s][tag]['rotation_amplitude_ratio'] for s in selected])}
                           for tag in tags}
        group['identity_rpe_degrees'] = mean_complete([value(rows[s][original], 'zero_rotation_rpe_degrees') for s in selected])
        group['repaired_minus_control_rpe_degrees'] = mean_complete([difference(value(rows[s][repaired], RPE), value(rows[s][control], RPE)) for s in selected])
    moving_groups = [g for g in groups if g['kind'] == 'moving']
    program_means = {tag: {metric: mean_complete([g['models'][tag][metric]['value'] for g in moving_groups])
                           for metric in (RPE, TRANSLATION, 'rotation_amplitude_ratio')} for tag in tags}
    delta = [g['repaired_minus_control_rpe_degrees']['value'] for g in moving_groups]
    seq_sets = {'all': list(rows),
                'moving_camera': [s for s in rows if manifest['sequences'][s]['metadata']['version'] in ('camera_only', 'both')],
                'fixed_camera': [s for s in rows if manifest['sequences'][s]['metadata']['version'] == 'tissue_only'],
                'camera_only': [s for s in rows if manifest['sequences'][s]['metadata']['version'] == 'camera_only'],
                'both': [s for s in rows if manifest['sequences'][s]['metadata']['version'] == 'both']}
    sequence_means = {}
    for name, selected in seq_sets.items():
        sequence_means[name] = {'n_sequences': len(selected), 'unique_pairs': len(selected) * 63,
            'models': {tag: {RPE: mean_complete([value(rows[s][tag], RPE) for s in selected]),
                             TRANSLATION: mean_complete([value(rows[s][tag], TRANSLATION) for s in selected]),
                             'rotation_amplitude_ratio': mean_complete([rows[s][tag]['rotation_amplitude_ratio'] for s in selected])}
                       for tag in tags},
            'identity_rpe_degrees': mean_complete([value(rows[s][original], 'zero_rotation_rpe_degrees') for s in selected]),
            'repaired_minus_control_rpe': mean_complete([difference(value(rows[s][repaired], RPE), value(rows[s][control], RPE)) for s in selected]),
            'paired_signs': signs([difference(value(rows[s][repaired], RPE), value(rows[s][control], RPE)) for s in selected])}
        for tag in tags:
            supplied = comparison['conditions'][tag]['groups'][name]['metrics'][RPE]['value']
            recalculated = sequence_means[name]['models'][tag][RPE]['value']
            if supplied is not None and recalculated is not None and abs(supplied - recalculated) > 1e-10:
                raise ValueError('recomputed mean differs from strict evaluator aggregation')
    intervention = paired_interventions(comparison, manifest, tags, references, intrinsics)
    for group in moving_groups:
        own_pairs = [p for p in intervention['pairs'] if p['camera_sequence'] in group['members']]
        group['intervention_pairs'] = len(own_pairs)
        group['tissue_intervention_paired_difference'] = {tag: mean_complete([p['models'][tag]['coupled_minus_camera_rpe'] for p in own_pairs]) for tag in tags}
    return {'artifact_type': 'completed_native_pose_analysis', 'manifest_sha256': claimed,
            'protocol': {'sequences': 100, 'native_pairs_each': 63, 'unique_pairs_total_per_checkpoint': 6300,
                         'source_frames_each': 64, 'fps': 30, 'available_duration_seconds': 33.6,
                         'native_interval_frames': 16, 'model_context_images': 9,
                         'tail_ownership': 'frozen earliest window; final overlap pair scored only once',
                         'dense_GT': 'excluded: mixed temporal horizon and invalid visibility',
                         'comparison_scope': 'same existing one held-out mesh; not new anatomy or new motion programs'},
            'tags': tags, 'sequence_weighted': sequence_means,
            'native_full_trajectory_groups': groups,
            'moving_program_equal_weight': {'groups_expected': 6, 'models': program_means,
                'identity_rpe_degrees': mean_complete([g['identity_rpe_degrees']['value'] for g in moving_groups]),
                'repaired_minus_control_rpe': mean_complete(delta), 'paired_group_signs': signs(delta),
                'distinct_rotation_programs': len({g['native_rotation_signature_rounded12'] for g in moving_groups}),
                'independence_caveat': 'Six full camera trajectories are not six independent rotation programs; no population CI or independent-seed claim.'},
            'matched_tissue_interventions': intervention,
            'inference_scope': ['Sequence-weighted mean and equal-six-program mean answer different weighting questions.',
                                'Retain all six moving groups, including singleton groups and adverse outcomes.',
                                'No bootstrap population interval from six shared programs or one fixed program.',
                                'Do not compare numerical RPE directly with sparse24 gaps32/64 as a model improvement.',
                                'No new external-native baseline scores inferred from old sparse rankings.']}

def write_tables(summary, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    tags = summary['tags']
    labels = {'all': 'All', 'moving_camera': 'Moving camera', 'fixed_camera': 'Fixed camera', 'camera_only': 'Camera only', 'both': 'Coupled'}
    rows = []
    for name, group in summary['sequence_weighted'].items():
        row = [labels[name], str(group['n_sequences'])] + [numeric(group['models'][tag][RPE]['value']) for tag in tags]
        row.append(numeric(group['identity_rpe_degrees']['value'])); rows.append(' & '.join(row) + r' \\')
    (output / 'native_pose_holdout_rows.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    rows = []
    for group in summary['native_full_trajectory_groups']:
        if group['kind'] != 'moving':
            continue
        row = [group['id'].replace('T0', 'T'), str(group['n_sequences'])] + [numeric(group['models'][tag][RPE]['value']) for tag in tags]
        row.append(numeric(group['repaired_minus_control_rpe_degrees']['value'])); rows.append(' & '.join(row) + r' \\')
    equal = summary['moving_program_equal_weight']
    row = ['Equal program mean', '6'] + [numeric(equal['models'][tag][RPE]['value']) for tag in tags] + [numeric(equal['repaired_minus_control_rpe']['value'])]
    rows += [r'\midrule', ' & '.join(row) + r' \\']
    (output / 'native_pose_program_rows.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    rows = []
    for tag, label in zip(tags, ['Original', 'Control', 'Repaired']):
        seq = summary['sequence_weighted']['moving_camera']['models'][tag]
        prog = equal['models'][tag]
        percent = lambda x: numeric(x * 100 if x is not None else None, 2)
        rows.append(' & '.join([label, percent(seq['rotation_amplitude_ratio']['value']), percent(prog['rotation_amplitude_ratio']['value']), numeric(seq[TRANSLATION]['value'])]) + r' \\')
    (output / 'native_pose_amplitude_rows.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    paired = summary['matched_tissue_interventions']
    rows = []
    if paired['intrinsics_verified']:
        for tag, label in zip(tags, ['Original', 'Control', 'Repaired']):
            row = paired['models'][tag]
            rows.append(' & '.join([label, '32', numeric(row['camera_mean']['value']), numeric(row['coupled_mean']['value']), numeric(row['paired_difference']['value'])]) + r' \\')
    else:
        rows.append('% Withheld: pending cross-twin native intrinsic-matrix audit.')
    (output / 'native_pose_intervention_rows.tex').write_text('\n'.join(rows) + '\n', encoding='utf-8')

def main():
    p = argparse.ArgumentParser(description=__doc__); here = Path(__file__).resolve().parent
    p.add_argument('--comparison', required=True); p.add_argument('--manifest', required=True)
    p.add_argument('--legacy-groups', default=str(here.parent / 'evidence/test_independence_audit.json'))
    p.add_argument('--snapshot', default=str(here / 'remote_source'))
    p.add_argument('--intrinsics', help='JSON mapping sequence_id to verified first native intrinsic matrix')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--tags', nargs=3, default=['original100k', 'control1000', 'repaired1000'])
    a = p.parse_args()
    summary = summarize(read(a.comparison), read(a.manifest), read(a.legacy_groups), a.snapshot, a.tags, read(a.intrinsics) if a.intrinsics else None)
    summary['source_sha256'] = {k: sha256_file(getattr(a, k)) for k in ('comparison', 'manifest', 'legacy_groups')}
    if a.intrinsics:
        summary['source_sha256']['intrinsics'] = sha256_file(a.intrinsics)
    output = Path(a.output_dir); write_json(output / 'native_pose_summary.json', summary); write_tables(summary, output)
    print(json.dumps({'sequence_weighted': summary['sequence_weighted']['all'], 'equal_six_groups': summary['moving_program_equal_weight'],
                      'paired_intervention_status': summary['matched_tissue_interventions']['publication_status']}, indent=2))

if __name__ == '__main__':
    main()
