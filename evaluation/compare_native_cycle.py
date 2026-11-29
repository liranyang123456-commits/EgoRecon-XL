"""Compare compatible full-duration reports without hiding failed denominators."""
import argparse
import json
import math
from pathlib import Path
from native_cycle_core import SCHEMA, METRIC_PROTOCOL, write_json

def compare(reports):
    if not reports:
        raise ValueError('no reports')
    provenance = [r['provenance'] for r in reports]
    if len({p['manifest_sha256'] for p in provenance}) != 1:
        raise ValueError('different input/timing manifests: comparison rejected')
    if any(r['schema'] != SCHEMA or p['metric_protocol'] != METRIC_PROTOCOL for r, p in zip(reports, provenance)):
        raise ValueError('different metric schemas: comparison rejected')
    if len({p['precision'] for p in provenance}) != 1:
        raise ValueError('different precision protocols: comparison rejected')
    if len({p.get('evaluation_scope', 'pose_and_dense') for p in provenance}) != 1:
        raise ValueError('different evaluated metric scopes: comparison rejected')
    tags = [p['tag'] for p in provenance]
    if len(tags) != len(set(tags)):
        raise ValueError('duplicate condition tags')
    if len({tuple(sorted(r['sequences'])) for r in reports}) != 1:
        raise ValueError('different expected sequence sets: comparison rejected')
    if any(r['status'] == 'running' for r in reports):
        raise ValueError('unfinished running report: comparison rejected')
    for sid in reports[0]['sequences']:
        available = [r['sequences'][sid] for r in reports if r['sequences'][sid]['status'] == 'complete']
        if len(available) < 2:
            continue
        reference_keys = {k for k in available[0]['metrics'] if k.startswith(('zero_', 'gt_'))}
        for other in available[1:]:
            for key in reference_keys:
                first, second = available[0]['metrics'][key], other['metrics'][key]
                for denominator in ('expected', 'valid', 'invalid_gt', 'invalid_pred', 'masked_out'):
                    if first[denominator] != second[denominator]:
                        raise ValueError(f'{sid}: reference denominator changed across conditions: {key}')
                if not math.isclose(first['sum'], second['sum'], rel_tol=1e-10, abs_tol=1e-7):
                    raise ValueError(f'{sid}: reference value changed across conditions: {key}')
    identities = {}
    for p in provenance:
        identities.setdefault(p['checkpoint_sha256'], []).append(p['tag'])
    entire = all(s['coverage']['entire_available_sequence'] for r in reports for s in r['sequences'].values())
    return {'schema': SCHEMA, 'manifest_sha256': provenance[0]['manifest_sha256'],
            'interpretation': 'sequence macro means; incomplete/invalid primary means are null; finite-subset values are diagnostic only',
            'coverage_claim': ('entire available native duration, not automatically complete biological cycles' if entire
                               else 'partial native-duration coverage; not a full-duration or biological-cycle result'),
            'reference_invariance': 'zero/GT sums and denominators checked across complete conditions',
            'same_checkpoint_byte_groups': [v for v in identities.values() if len(v) > 1],
            'replicate_warning': 'same seed/checkpoint continuations are paired conditions, not independent seed repetitions',
            'conditions': {p['tag']: {'status': r['status'], 'provenance': p, 'groups': r['groups']} for p, r in zip(provenance, reports)},
            'per_sequence': {sid: {p['tag']: {'status': r['sequences'][sid]['status'],
                'coverage': r['sequences'][sid]['coverage'], 'rotation_amplitude_ratio': r['sequences'][sid].get('rotation_amplitude_ratio'),
                'metrics': r['sequences'][sid].get('metrics', {}), 'failures': r['sequences'][sid].get('failures', [])}
                for p, r in zip(provenance, reports)} for sid in reports[0]['sequences']}}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reports', nargs='+'); p.add_argument('--output', required=True)
    a = p.parse_args()
    result = compare([json.loads(Path(path).read_text(encoding='utf-8')) for path in a.reports])
    write_json(a.output, result)
    print(a.output)

if __name__ == '__main__':
    main()
