"""Safely extract exactly seven verified OBJ members, audit, and package for root upload."""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE/'official_meshes/official_c3vdv2'
REMOTE='/data/egorecon/workspace/experiments/independent_validation_20261121/assets/official_c3vdv2'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()


def main():
    manifest_path=HERE/'official_mesh_download_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    if not manifest['download_authorization']['granted'] or manifest['verified_archive_count']!=7:
        raise ValueError('Seven authorized/checksum-verified official archives are required')
    BASE.mkdir(parents=True,exist_ok=True);inventory=[]
    for row in manifest['assets']:
        mid=row['mesh_id'];archive=Path(row['local_archive'])
        if sha(archive)!=row['sha256']:raise ValueError('Archive changed since download receipt')
        member=row['obj_members'][0]
        destination=BASE/'meshes'/mid/(mid+'.obj')
        if not destination.resolve().is_relative_to(BASE.resolve()):raise ValueError('Unsafe extraction target')
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            if sha(destination)!=member['sha256']:raise ValueError('Existing extracted OBJ is different; refusing overwrite')
        else:
            with zipfile.ZipFile(archive) as z:
                info=z.getinfo(member['name'])
                if Path(info.filename).name!=mid+'.obj' or info.is_dir():raise ValueError('Unexpected mesh member')
                with z.open(info) as source,destination.open('xb') as target:shutil.copyfileobj(source,target,1048576)
            if sha(destination)!=member['sha256']:raise ValueError('Extracted OBJ SHA does not match archive member')
        inventory.append({'mesh_id':mid,'path':str(destination.resolve()),'archive_path':str(archive),
                          'publisher_md5':row['publisher_md5'],'source_url':row['source_url'],'source_anatomy_id':row['source_anatomy_id']})
    inventory_path=BASE/'source_asset_inventory.local.json'
    inventory_path.write_text(json.dumps({'assets':inventory},indent=2),encoding='utf8')
    local_registry=BASE/'mesh_registry.local.json';audit_path=BASE/'mesh_geometry_audit.json'
    if local_registry.exists() or audit_path.exists():raise FileExistsError('Canonical geometry audit already exists; preserve its receipt and use a new explicit revision')
    subprocess.run([sys.executable,str(HERE/'audit_mesh_asset_registry.py'),'--input-json',str(inventory_path),
                    '--output-registry',str(local_registry),'--output-audit',str(audit_path)],check=True)
    registry=json.loads(local_registry.read_text(encoding='utf8'))
    remote_registry=json.loads(json.dumps(registry))
    for mesh in remote_registry['meshes']:
        mesh['local_audited_obj_path']=mesh['path']
        mesh['path']=REMOTE+'/meshes/'+mesh['mesh_id']+'/'+mesh['mesh_id']+'.obj'
    remote_registry['audit_path']=REMOTE+'/mesh_geometry_audit.json'
    remote_registry['source_registry_sha256']=sha(local_registry)
    (BASE/'mesh_registry.remote.json').write_text(json.dumps(remote_registry,indent=2),encoding='utf8')
    citation={'license':'CC BY 4.0','license_url':'https://creativecommons.org/licenses/by/4.0/',
       'download_authorization':manifest['download_authorization'],'website':'https://durrlab.github.io/C3VDv2/',
       'dataset_doi':'10.7281/T1/JC64MK','dataset_title':'Data associated with the publication: C3VDv2: 3D colonoscopy video dataset with enhanced realism',
       'dataset_repository':'Johns Hopkins Research Data Repository','dataset_publication_year':2025,
       'paper_citation_as_requested_by_official_site':{'authors':['Mayank V. Golhar','Lucas Sebastian Galeano Fretes','Loren Ayers','Venkata S. Akshintala','Taylor L. Bobrow','Nicholas J. Durr'],
          'title':'C3VDv2-Colonoscopy 3D video dataset with enhanced realism','journal':'Scientific Data','year':2026,'publication_doi':'not supplied in the inspected website citation; do not invent'},
       'license_scope':'These c1/c2 C3VDv2 regional OBJ archives. Original C3VDv1 is separately CC BY-NC-SA4.0 and was not substituted.',
       'source_anatomy_scope':'Official website describes two colon shapes c1/c2, each divided into7–8 regions. New c2_descending/c2_sigmoid are two regions of c2, shared with prior c2_cecum testing.',
       'official_sources_inspected':['https://durrlab.github.io/C3VDv2/','https://archive.data.jhu.edu/dataset.xhtml?persistentId=doi%3A10.7281%2FT1%2FJC64MK'],
       'modification_note':'OBJ member bytes are unchanged. The simulation adapter later subtracts the vertex mean and applies declared synthetic deformations; those products are not original registered clinical videos.',
       'archive_download_manifest_sha256':sha(manifest_path),'geometry_audit_sha256':sha(audit_path),'models_evaluated':0}
    (BASE/'official_citation_and_license_receipt.json').write_text(json.dumps(citation,indent=2,ensure_ascii=False),encoding='utf8')
    shutil.copyfile(manifest_path,BASE/'official_mesh_download_manifest.json')
    code=BASE/'generation';code.mkdir(exist_ok=True)
    for filename in ['choose_geometry_anchor.py','prepare_independent_generation.py']:
        shutil.copyfile(HERE/filename,code/filename)
    commands=f'''Official C3VDv2 source-asset package. No model inference result.

Remote extraction destination:
{REMOTE}

All7 OBJ files preserve exact publisher-archive member bytes. mesh_geometry_audit.json
compares both proposed new regions against all5 canonical assets and each other.
mesh_registry.remote.json admits only the2 new regional assets. They share source
anatomy C3VDv2_c2; this is NOT validation on2 independent new colon anatomies.

Root should verify the archive SHA and extract into the exact destination above.
Then the geometry-only preflight command is:
R=/data/egorecon/workspace/experiments/independent_validation_20261121
ASSETS="$R/assets/official_c3vdv2"
BLENDER="$R/runtime/blender-4.2.23-linux-x64/blender"
"$BLENDER" -b --python "$ASSETS/generation/choose_geometry_anchor.py" -- --mesh-registry "$ASSETS/mesh_registry.remote.json" --output "$ASSETS/anchors.json" --report "$ASSETS/anchor_geometry_qa.json"

The selector requires Blender mathutils/BVHTree, not PyTorch. It uses fixed geometry-only
thresholds and every planned sampled camera/tissue view. Real RGB/EXR label QA is still
required before inference. A failed selector is a recorded geometry blocker, never a
reason to silently alter camera programs or choose cases by model accuracy.

After source/geometry-only placement passes, prepare the isolated jobs:
python "$ASSETS/generation/prepare_independent_generation.py" --source-scripts /data/egorecon/workspace/scripts --mesh-registry "$ASSETS/mesh_registry.remote.json" --anchor-json "$ASSETS/anchors.json" --output "$R/new_mesh_raw"

The default source[-65,0,0] lies outside the sigmoid OBJ x-bounds; do not omit anchors.json.
Read official_citation_and_license_receipt.json before redistributing derivative renders.
'''
    (BASE/'README_AND_REMOTE_COMMANDS.txt').write_text(commands,encoding='utf8')
    members=[f for f in BASE.rglob('*') if f.is_file() and f.name!='asset_members_sha256.json']
    checks=[{'path':f.relative_to(BASE).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(members)]
    (BASE/'asset_members_sha256.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    members.append(BASE/'asset_members_sha256.json')
    target=HERE/'official_c3vdv2_assets.tar.gz'
    if target.exists():raise FileExistsError('Do not overwrite an existing asset package')
    with tarfile.open(target,'w:gz',compresslevel=6) as tf:
        for f in sorted(members):tf.add(f,arcname=f.relative_to(BASE).as_posix(),recursive=False)
    with tarfile.open(target,'r:gz') as tf:
        for row in checks:
            data=tf.extractfile(row['path']).read()
            if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Packaged asset member checksum mismatch')
    receipt={'archive':str(target.resolve()),'bytes':target.stat().st_size,'sha256':sha(target),'members':len(members),
             'all_member_hashes_verified':True,'remote_destination':REMOTE,'mesh_registry_local':str(local_registry.resolve()),
             'mesh_registry_remote':str((BASE/'mesh_registry.remote.json').resolve()),'geometry_audit_sha256':sha(audit_path),
             'new_regions_admitted':[m['mesh_id'] for m in registry['meshes']],'new_source_anatomies':['C3VDv2_c2'],
             'geometry_anchor_status':'not_yet_run_requires_Blender','model_inference_performed':False}
    (HERE/'official_mesh_asset_package_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
