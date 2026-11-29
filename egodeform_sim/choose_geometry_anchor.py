"""Blender-only, model-free camera placement preflight for registered new meshes.

This is geometry QA, not a model score or permission to count a mesh as unseen.
Run: blender -b --python choose_geometry_anchor.py -- --mesh-registry registry.json
     --output anchors.json --report anchor_geometry_qa.json
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from prepare_independent_generation import camera_program,FRAME_IDS,sha


def read_mesh(path):
    # Exact triangle/centering convention of recovered prepare_simulation.read_obj.
    vertices=[];faces=[]
    for line in Path(path).read_text(encoding='utf8').splitlines():
        if line.startswith('v '):vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):faces.append([int(x.split('/')[0])-1 for x in line.split()[1:4]])
    vertices=np.asarray(vertices,np.float32);faces=np.asarray(faces,np.int32)
    if not len(vertices) or not len(faces):raise ValueError('Empty triangular OBJ')
    return vertices-vertices.mean(0),faces


def bvh(vertices,faces):
    return BVHTree.FromPolygons(vertices.tolist(),faces.tolist(),all_triangles=True)


F=320/(2*np.tan(np.deg2rad(35)))
PIXELS=[(x,y) for y in np.linspace(16,240,5) for x in np.linspace(16,304,7)]
RAYS=[np.array([(x-160)/F,(y-128)/F,1.]) for x,y in PIXELS]
RAYS=[r/np.linalg.norm(r) for r in RAYS]
SIDE_RAYS=[np.array(v,float) for v in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)]]


def view_check(tree,pose):
    origin=Vector(pose[:3,3]);depths=[]
    for ray in RAYS:
        direction=pose[:3,:3]@ray
        location,normal,index,distance=tree.ray_cast(origin,Vector(direction),500.)
        if index is not None:
            z=distance*ray[2]
            if .5<=z<=300.:depths.append(z)
    side_hits=0
    for ray in SIDE_RAYS:
        location,normal,index,distance=tree.ray_cast(origin,Vector(pose[:3,:3]@ray),150.)
        if index is not None and 1.<=distance<=150.:side_hits+=1
    return {'coverage':len(depths)/len(RAYS),'side_hits':side_hits,
            'median_camera_z_mm':float(np.median(depths)) if depths else None,
            'pass':len(depths)/len(RAYS)>=.8 and side_hits==4}


def candidate_anchors(rest):
    result=[[-65.,0.,0.]]
    extent=np.ptp(rest[:,0]);width=max(1.,.04*extent)
    # Fixed ascending x quantiles; no model or RGB score participates in ordering.
    for q in np.linspace(.1,.9,17):
        x=float(np.quantile(rest[:,0],q));section=rest[np.abs(rest[:,0]-x)<=width]
        if len(section)>=10:
            result.append([x,float(np.median(section[:,1])),float(np.median(section[:,2]))])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh-registry',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    if a.output.exists() or a.report.exists():raise FileExistsError('Do not overwrite frozen anchor evidence')
    registry=json.loads(a.mesh_registry.read_text(encoding='utf8'));chosen={};reports={}
    for mesh in registry['meshes']:
        if not mesh.get('eligibility_verified') or sha(mesh['path'])!=mesh['sha256']:raise ValueError('Unverified mesh')
        rest,faces=read_mesh(mesh['path']);rest_tree=bvh(rest,faces)
        base=np.eye(4);base[:3,:3]=[[0,0,1],[-1,0,0],[0,1,0]]
        checked=[];phase_trees={}
        for tid,amp,cycles in [('D00',0,0),('D01',2.,2),('D02',4.,3)]:
            for raw in FRAME_IDS:
                displacement=amp*np.sin(2*np.pi*cycles*raw/256)
                key=round(float(displacement),7)
                if key not in phase_trees:
                    points=rest.copy();points[:,2]+=displacement
                    points[:,1]+=.15*displacement*np.tanh(rest[:,0]/25.)
                    phase_trees[key]=bvh(points,faces)
        for candidate_id,xyz in enumerate(candidate_anchors(rest)):
            base[:3,3]=xyz;initial=view_check(rest_tree,base)
            record={'candidate_id':candidate_id,'anchor_xyz_mm':xyz,'initial':initial}
            if not initial['pass']:
                record['status']='rejected_geometry';checked.append(record);continue
            minimum_coverage=1.;minimum_side_hits=4;failures=[];views=0
            for n in range(7):
                poses=camera_program(n,base)[0] if n else np.repeat(base[None],257,axis=0)
                for tid,amp,cycles in [('D00',0,0),('D01',2.,2),('D02',4.,3)]:
                    for raw in FRAME_IDS:
                        key=round(float(amp*np.sin(2*np.pi*cycles*raw/256)),7)
                        result=view_check(phase_trees[key],poses[raw]);views+=1
                        minimum_coverage=min(minimum_coverage,result['coverage']);minimum_side_hits=min(minimum_side_hits,result['side_hits'])
                        if not result['pass']:
                            failures.append({'camera':f'P{n:02d}','tissue':tid,'raw_frame_id':int(raw),**result})
            record.update({'tested_views':views,'minimum_coverage':minimum_coverage,'minimum_side_hits':minimum_side_hits,'failed_views':len(failures),'failures':failures})
            record['status']='passes_all_geometry_views' if not failures else 'rejected_geometry'
            checked.append(record)
            if not failures:chosen[mesh['mesh_id']]=xyz;break
        reports[mesh['mesh_id']]={'mesh_sha256':mesh['sha256'],'candidates':checked,'selected':chosen.get(mesh['mesh_id'])}
    report={'status':'geometry_anchors_selected_render_QA_still_required' if len(chosen)==len(registry['meshes']) else 'blocked_no_admissible_anchor',
            'model_predictions_used':False,'geometry_only':True,'source_registry_sha256':sha(a.mesh_registry),'script_sha256':sha(__file__),
            'camera_program_source_sha256':sha(HERE/'prepare_independent_generation.py'),
            'thresholds':{'fov_grid':[7,5],'minimum_valid_hit_fraction':.8,'camera_z_mm':[.5,300.],'side_wall_hits_required':4,'side_wall_distance_mm':[1.,150.]},
            'selection':'first admissible candidate in fixed original-anchor then ascending x-quantile order; no model feedback',
            'scope':'sparse ray enclosure and visible-surface check, not a mathematical certificate of lumen containment; inspect actual RGB/Position/depth before inference',
            'meshes':reports}
    a.report.write_text(json.dumps(report,indent=2),encoding='utf8')
    if len(chosen)!=len(registry['meshes']):raise RuntimeError('No anchor passes all geometry-only views; do not infer or silently alter motion')
    a.output.write_text(json.dumps(chosen,indent=2),encoding='utf8')
    print(json.dumps({'selected_anchors':chosen,'models_evaluated':0}))


if __name__=='__main__':main()
