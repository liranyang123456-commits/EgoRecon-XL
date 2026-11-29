#!/usr/bin/env python3
"""Derive a real-data pose manifest whose intrinsics are perturbed, for a sensitivity check.

Images and poses are copied unchanged; the two focal lengths are multiplied by --focal-scale (principal point
untouched). The audited loader takes the intrinsics from every NPZ and requires them to equal the record's
matrix, so both are rewritten. The result is validated through the audited loader before anything is run on it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True, help='new benchmark directory (must not exist)')
ap.add_argument('--focal-scale', type=float, required=True)
ap.add_argument('--tag', required=True, help='suffix for the protocol id and the benchmark directory names')
ap.add_argument('--validation-code', type=Path, required=True)
a = ap.parse_args()
sys.path.insert(0, str(a.validation_code))
from evaluate_pose_manifest import load_sequence, validate_manifest  # noqa: E402

a.out.mkdir(parents=True, exist_ok=False)
source = json.loads(a.manifest.read_text())
scale = np.eye(3)
scale[0, 0] = scale[1, 1] = a.focal_scale
records = {}
for name, record in source['sequences'].items():
    clip_dir = a.out / 'frames' / name
    clip_dir.mkdir(parents=True)
    files = []
    for i, path in enumerate(record['source_files']):
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        arrays['intrinsic'] = scale @ np.asarray(arrays['intrinsic'], dtype=np.float64)
        target = clip_dir / f'{i:04d}.npz'
        np.savez_compressed(target, **arrays)
        files.append(str(target))
    copy = dict(record)
    copy['source_files'] = files
    copy['intrinsic'] = arrays['intrinsic'].tolist()
    records[name] = copy
manifest = dict(source)
manifest['sequences'] = records
manifest['protocol_id'] = f"{source['protocol_id']}_{a.tag}"
manifest['purpose'] = f"{source.get('purpose', 'real pose benchmark')}; sensitivity check {a.tag}"
manifest['protocol'] = dict(source.get('protocol', {}), intrinsics_perturbation=(
    f'both focal lengths multiplied by {a.focal_scale}; principal point, images and poses unchanged'))
for name, record in validate_manifest(manifest).items():
    _, _, K, _ = load_sequence(record)
    if not np.allclose(K, scale @ np.asarray(source['sequences'][name]['intrinsic'])):
        raise SystemExit(f'{name}: perturbed intrinsics were not read back')
(a.out / a.manifest.name).write_text(json.dumps(manifest, indent=2))
print(json.dumps({'clips': len(records), 'tag': a.tag, 'focal_scale': a.focal_scale, 'manifest': str(a.out / a.manifest.name)}))
