"""Fail-closed validation of rendered material-time correspondence metadata."""
import hashlib
import json
import math
from pathlib import Path

SCHEMA = 'egorecon-render-material-v1'


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_render_contract(sequence, job, stride):
    """Validate declared horizon and every recorded RGB/EXR before export.

    This proves file lineage and intended time correspondence. Independent
    numerical material-motion QA must additionally verify the renderer output.
    """
    sequence = Path(sequence)
    if type(job.get('flow_horizon_frames')) is not int or job['flow_horizon_frames'] != stride:
        raise ValueError('job flow_horizon_frames must explicitly equal export stride')
    ids = job.get('render_frame_ids')
    if (not isinstance(ids, list) or len(ids) < 2 or any(type(i) is not int for i in ids)
            or ids != sorted(set(ids)) or min(ids) < 0 or max(ids) >= job['frames']):
        raise ValueError('job render_frame_ids must be sorted unique in-range raw frame IDs')
    path = sequence / 'render_contract.json'
    if not path.exists():
        raise ValueError('A completed renderer material contract is required; old EXRs are not horizon-verified')
    contract = json.loads(path.read_text(encoding='utf8'))
    if contract.get('schema') != SCHEMA or contract.get('status') != 'complete':
        raise ValueError('Renderer contract is absent, incomplete or has an unsupported schema')
    if contract.get('job_sha256') != sha256_file(sequence / 'job.json'):
        raise ValueError('job.json changed after rendering')
    inputs = ('vertices.npy','vertex_frame_ids.npy','rest_vertices.npy','faces.npy','poses.npy','intrinsic.npy')
    hashes = job.get('input_sha256', {})
    if set(hashes) != set(inputs) or contract.get('input_sha256') != hashes:
        raise ValueError('Job and render contract must bind all six input arrays by SHA-256')
    for name in inputs:
        if not (sequence / name).is_file() or sha256_file(sequence / name) != hashes[name]:
            raise ValueError('Render input changed: ' + name)
    renderer_hash = contract.get('renderer_sha256', '')
    if len(renderer_hash) != 64 or any(c not in '0123456789abcdef' for c in renderer_hash):
        raise ValueError('Renderer SHA-256 missing or malformed')
    if contract.get('frame_ids') != ids or contract.get('flow_horizon_frames') != stride:
        raise ValueError('Renderer and job frame IDs/horizon disagree')
    if not math.isclose(float(contract.get('fps', -1)), float(job['fps']), rel_tol=0, abs_tol=1e-12):
        raise ValueError('Renderer and job FPS disagree')
    rows = contract.get('frames', [])
    if len(rows) != len(ids) or {row.get('frame_id') for row in rows} != set(ids):
        raise ValueError('Incomplete or duplicate rendered frame records')
    pairs = []
    for row in rows:
        i = row['frame_id'];expected_next = i + stride if i + stride < job['frames'] else None
        if expected_next is not None and expected_next not in ids:
            raise ValueError(f'Missing target frame {expected_next} for source {i}')
        if row.get('next_frame_id') != expected_next:
            raise ValueError(f'Material horizon mismatch in rendered frame {i}')
        for kind, folder, ext in [('exr', 'gt', 'exr'), ('rgb', 'rgb', 'png')]:
            rel = f'{folder}/{i:06d}.{ext}'
            if row.get(kind + '_path') != rel:
                raise ValueError(f'Unexpected {kind} path for frame {i}')
            if not (sequence / rel).is_file() or sha256_file(sequence / rel) != row.get(kind + '_sha256'):
                raise ValueError(f'Missing or changed {kind} file for frame {i}')
        if expected_next is not None:
            pairs.append(i)
    return {'pair_indices': sorted(pairs), 'frame_ids': ids,
            'contract_sha256': sha256_file(path), 'renderer_sha256': renderer_hash,
            'flow_horizon_frames': stride, 'schema': SCHEMA, 'input_sha256': hashes}
