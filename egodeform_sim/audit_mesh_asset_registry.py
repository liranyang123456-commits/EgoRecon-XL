"""Audit seven official source assets before granting the two planned mesh eligibilities.

Input: {assets:[{mesh_id,path,archive_path,publisher_md5,source_url,source_anatomy_id}]}.
The publisher checksum must be copied from the named official file record, not calculated
from the downloaded file and then supplied as if it were an external checksum.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'remote_source/workspace/scripts'))
from prepare_simulation import read_obj

OLD={'c1_ascending','c1_cecum','c1_descending','c1_transverse1','c2_cecum'}
NEW={'c2_descending','c2_sigmoid'}


def digest(path,kind='sha256'):
    h=hashlib.new(kind)
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def array_hash(array):return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-json',type=Path,required=True)
    p.add_argument('--output-registry',type=Path,required=True)
    p.add_argument('--output-audit',type=Path,required=True)
    a=p.parse_args()
    if a.output_registry.exists() or a.output_audit.exists():raise FileExistsError('Preserve existing eligibility receipts')
    assets=json.loads(a.input_json.read_text(encoding='utf8'))['assets']
    if len(assets)!=7 or {m['mesh_id'] for m in assets}!=OLD|NEW:raise ValueError('Require all five canonical assets and both planned targets')
    rows={};problems=[]
    for asset in assets:
        mid=asset['mesh_id'];path=Path(asset['path']);archive=Path(asset['archive_path'])
        expected=asset['publisher_md5'].lower()
        if not re.fullmatch('[a-f0-9]{32}',expected):raise ValueError('Missing independently sourced publisher MD5')
        if not (asset['source_url'].startswith('https://archive.data.jhu.edu/') or asset['source_url']=='https://doi.org/10.7281/T1/JC64MK'):
            raise ValueError('Official source file record or exact official dataset DOI required')
        if path.stem!=mid:raise ValueError('OBJ filename is not the expected canonical regional identity')
        actual_md5=digest(archive,'md5')
        if actual_md5!=expected:problems.append(mid+': publisher archive checksum mismatch')
        verts,faces=read_obj(path)
        if not np.isfinite(verts).all() or len(verts)<4 or len(faces)<2:raise ValueError('Invalid mesh geometry')
        if faces.min()<0 or faces.max()>=len(verts):raise ValueError('Invalid OBJ triangle indices')
        centered=verts.astype(np.float64)-verts.astype(np.float64).mean(0)
        quantized=np.round(centered,5)
        ordered=quantized[np.lexsort((quantized[:,2],quantized[:,1],quantized[:,0]))]
        radius=np.sort(np.round(np.linalg.norm(centered,axis=1),5))
        scale=float(np.linalg.norm(np.ptp(centered,axis=0)))
        normalized_radius=np.sort(np.round(np.linalg.norm(centered,axis=1)/scale,7))
        rows[mid]={'mesh_id':mid,'path':str(path.resolve()),'sha256':digest(path),'source_anatomy_id':asset['source_anatomy_id'],
                   'archive_path':str(archive.resolve()),'archive_sha256':digest(archive),'publisher_md5':expected,'actual_md5':actual_md5,'archive_checksum_verified':actual_md5==expected,
                   'source_url':asset['source_url'],'vertices':len(verts),'triangles':len(faces),'bbox_extent_mm':np.ptp(verts,axis=0).tolist(),
                   'centered_sorted_vertices_sha256_1e5':array_hash(ordered),'sorted_center_radius_sha256_1e5':array_hash(radius),
                   'scale_normalized_radius_sha256_1e7':array_hash(normalized_radius)}
    comparisons=[]
    for new in sorted(NEW):
        for ref in sorted((OLD|NEW)-{new}):
            if ref in NEW and ref<new:continue
            left,right=rows[new],rows[ref]
            same={k:left[k]==right[k] for k in ['sha256','centered_sorted_vertices_sha256_1e5','sorted_center_radius_sha256_1e5','scale_normalized_radius_sha256_1e7']}
            alias=any(same.values())
            comparisons.append({'target':new,'reference':ref,'matching_fingerprints':same,'possible_alias_requires_review':alias})
            if alias:problems.append(new+' possibly aliases '+ref)
    out={'status':'passed_source_checksum_and_fingerprint_gate' if not problems else 'blocked','source_inventory_sha256':digest(a.input_json),'assets':rows,'comparisons':comparisons,'problems':problems,
         'scope':'Official regional asset identity plus checksum and exact geometry fingerprints. Fingerprints detect exact/translated/reordered/rigid or uniformly scaled equal vertex sets, not all remesh/submesh derivations. Distinct regions of the c2 colon remain source-anatomy related.',
         'new_region_count':2,'new_independent_whole_colon_identity_count':0,'old_test_source_anatomy_overlap':'c2_cecum shares source colon c2 with both planned new regions',
         'remaining_admission':['geometry-only camera placement','actual rendered RGB/EXR/GT label QA before inference'],'models_evaluated':0}
    a.output_audit.write_text(json.dumps(out,indent=2),encoding='utf8')
    if problems:raise ValueError('; '.join(problems))
    registry={'meshes':[dict(rows[mid],eligibility_verified=True) for mid in sorted(NEW)],'audit_path':str(a.output_audit.resolve()),'audit_sha256':digest(a.output_audit),
              'eligibility_scope':'disjoint named regional assets from canonical training and previous test assets; not new independent whole-colon anatomy'}
    a.output_registry.write_text(json.dumps(registry,indent=2),encoding='utf8')
    print(json.dumps({'status':out['status'],'mesh_ids':sorted(NEW),'models_evaluated':0}))


if __name__=='__main__':main()
