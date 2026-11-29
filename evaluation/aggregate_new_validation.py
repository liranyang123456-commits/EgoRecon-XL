"""Audit and aggregate frozen v2/v3 new-region pose results, without running models.

Supported inputs: evaluate_pose_manifest.py output directories for XL and
evaluate_external_native_pose.py/evaluate_reloc3r_native_pose.py directories.
Missing methods/cases stay missing. No frame/window-based population intervals,
no repeated-control replication, no dense scores or old/native ranking mixing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from evaluate_pose_manifest import angles, score_pose, sha256, write_json
from evaluate_external_native_pose import score_rotation_only


METHODS = ('original', 'control', 'repaired', 'identity', 'vggt', 'streamvggt', 'reloc3r512')
XL = {'original', 'control', 'repaired'}
METRICS = ('rpe_r', 'gt_rotation_degrees', 'pred_rotation_degrees', 'rotation_ratio',
           'translation_error_mm', 'path_ratio', 'ate_sim3_mm', 'head_rpe_r', 'final_minus_head_rpe_r')
EPS = 1e-7


def contract(protocol):
    return {
        'status': 'schema_and_analysis_plan_only_no_results',
        'protocol_id': protocol['protocol_id'],
        'expected_sequences': protocol['design']['planned_unique_sequences_for_two_meshes'],
        'expected_conditions': {'camera_only': 12, 'tissue_only': 4, 'both': 24},
        'expected_native_images_per_sequence': 17, 'expected_unique_pairs_per_sequence': 16,
        'expected_total_unique_pairs_per_method': 640,
        'expected_moving_sequences': 36, 'expected_fixed_sequences': 4,
        'expected_gt_nonzero_translation_sequences': 24,
        'expected_gt_zero_translation_sequences': 16,
        'expected_counterfactual_pairs': 24, 'unique_reused_camera_controls': 12,
        'methods': list(METHODS),
        'comparison_limits': [
            'Two new regional meshes share c2 source anatomy; not two independent patients or new whole-colon identities.',
            'One frozen training realization per XL checkpoint; no independent-seed replication.',
            'XL/VGGT/StreamVGGT use nine raw frames per window; Reloc3r uses two raw frames per pair.',
            'Method-native resizing/normalization differs. StreamVGGT resets cache per window; this is not full-video persistent streaming.',
            'StreamVGGT versus VGGT is a method comparison, not an attention-only causal ablation.',
            'Repaired versus control is an equal-budget implementation comparison trained with legacy dense targets, not corrected-GT retraining.',
            'Only two prescribed respiratory waveforms (2/3 verified analytical cycles); no broad tissue-family or physiological generalization.',
            'All sequence means retain failures. Frame/window counts and reused controls are not independent trial counts.',
            'External translation/path/ATE is withheld. XL path/ATE is undefined for pure rotation and fixed camera.',
            'Dense metrics require the corrected independently validated material/visibility pipeline and are not loaded here.',
        ],
    }


def validate_design(manifest, protocol, protocol_hash):
    if manifest.get('protocol_id') != protocol['protocol_id'] or manifest.get('protocol_sha256') != protocol_hash:
        raise ValueError('Manifest and frozen protocol identity differ')
    if manifest.get('purpose') != 'new_anatomy' or not protocol['protocol_id'].endswith(('_v2', '_v3')):
        raise ValueError('This aggregator requires the separately labelled v2/v3 new-region branch and exact frozen protocol hash')
    records = manifest['sequences']
    if manifest.get('failures') or manifest.get('failed_sequence_count', 0):
        raise ValueError('Manifest inputs failed; results cannot stand in for the full design')
    if len(records) != 40 or manifest.get('declared_sequence_count') != 40:
        raise ValueError('Expected all 40 prospectively defined sequences')
    meshes = set(protocol['split']['target_new_mesh_ids'])
    programs = {p['camera_program_id'] for p in protocol['design']['camera_programs']}
    tissues = {p['tissue_program_id'] for p in protocol['design']['tissue_programs']}
    expected = {(m,p,'D00','camera_only') for m in meshes for p in programs}
    expected |= {(m,'P00',d,'tissue_only') for m in meshes for d in tissues}
    expected |= {(m,p,d,'both') for m in meshes for p in programs for d in tissues}
    cells = [(r['mesh_id'],r['camera_program_id'],r['tissue_program_id'],r['condition']) for r in records.values()]
    if len(set(cells)) != 40 or set(cells) != expected:
        raise ValueError('Missing/duplicated/unplanned factor cell')
    frame_ids = protocol['sampling']['new_257_raw_frames']['frame_ids']
    fps = protocol['design']['generation']['fps']
    for sid,r in records.items():
        if not r.get('mesh_eligibility_verified') or not r.get('native_chain_validated'):
            raise ValueError('Unverified mesh or native pose chain: '+sid)
        if len(r.get('mesh_sha256','')) != 64:
            raise ValueError('Missing geometry SHA: '+sid)
        if r['frame_ids'] != frame_ids or not np.allclose(r['timestamps_seconds'],np.array(frame_ids)/fps,atol=1e-12,rtol=0):
            raise ValueError('Wrong source frames/cadence/endpoints: '+sid)
        if len(r.get('rgb_sha256',[])) != 17 or len(r.get('source_files',[])) != 17:
            raise ValueError('Incomplete input hashes/source frame list: '+sid)
    return records


def same_input(frozen, verified):
    for key in ('frame_ids','timestamps_seconds','rgb_sha256','gt_camera_trace_sha256','frame_source_fields','intrinsic'):
        if frozen.get(key) != verified.get(key):
            raise ValueError('Verified input differs from frozen manifest: '+key)
    gt = np.asarray(verified.get('gt_c2w'), dtype=np.float64)
    if gt.shape != (len(frozen['frame_ids']),4,4) or not np.isfinite(gt).all():
        raise ValueError('Verified reference camera poses missing/invalid')
    if not np.allclose(gt[:,:3,:3] @ gt[:,:3,:3].transpose(0,2,1),np.eye(3),atol=1e-5,rtol=0):
        raise ValueError('Invalid reference rotation')
    if not np.allclose(np.linalg.det(gt[:,:3,:3]),1,atol=1e-5,rtol=0):
        raise ValueError('Reference handedness not made proper by shared world gauge')
    return gt


def load_run(method, directory, manifest_hash, protocol):
    directory = Path(directory)
    if (directory/'results.json').exists():
        report = json.loads((directory/'results.json').read_text())
        rows, provenance = report['sequences'], report['provenance']
    else:
        rows = json.loads((directory/'per_sequence.json').read_text())
        provenance = json.loads((directory/'provenance.json').read_text())
    if provenance.get('manifest_sha256') != manifest_hash:
        raise ValueError(method+': evaluated a different manifest')
    context = provenance.get('context', provenance.get('context_frames'))
    if context != (2 if method=='reloc3r512' else 9):
        raise ValueError(method+': unexpected inference context')
    if method in XL:
        expected = next(x['checkpoint_sha256'] for x in protocol['models'] if x['id']==method)
        if provenance.get('checkpoint_sha256') != expected:
            raise ValueError(method+': wrong frozen checkpoint')
    elif provenance.get('method') != method:
        raise ValueError(method+': external adapter identity differs')
    if len(provenance.get('checkpoint_sha256','')) != 64:
        raise ValueError(method+': checkpoint identity is absent')
    verified = json.loads((directory/'verified_manifest.json').read_text())['sequences']
    return {'directory':directory,'rows':rows,'provenance':provenance,'verified':verified}


def audited_rows(method, run, records, references):
    if set(run['rows'])-set(records):
        raise ValueError(method+': contains unplanned sequence IDs')
    output = {}
    for sid, rec in records.items():
        row = run['rows'].get(sid, {'status':'missing','error':'Not present in output'})
        if row.get('status') != 'complete':
            output[sid] = dict(row)
            continue
        gt = same_input(rec,run['verified'].get(sid,{}))
        if not np.allclose(gt,references[sid],atol=1e-10,rtol=0):
            raise ValueError(method+': reference poses differ across methods')
        pose_path = (run['directory']/row['pose_file']).resolve()
        if not pose_path.is_relative_to(run['directory'].resolve()):
            raise ValueError('Result pose path escapes its run directory')
        with np.load(pose_path,allow_pickle=False) as data:
            relative = np.asarray(data['relative'],dtype=np.float64)
            if method in XL:
                new,_ = score_pose(gt,relative,data['head_rotation'] if 'head_rotation' in data else None)
            else:
                new = score_rotation_only(gt,relative)
        for key in ('rpe_r','gt_rotation_degrees','pred_rotation_degrees','rotation_ratio'):
            if row.get(key) is None and new[key] is None: continue
            if row.get(key) is None or new[key] is None or not np.isclose(row[key],new[key],atol=1e-8,rtol=1e-8):
                raise ValueError(method+': stored metric does not reproduce: '+sid+' '+key)
        for key in ('pair_rotation_error','pair_gt_rotation','pair_pred_rotation'):
            if not np.allclose(row[key],new[key],atol=1e-8,rtol=1e-8):
                raise ValueError(method+': per-pair values differ: '+sid+' '+key)
        if len(new['pair_rotation_error']) != 16:
            raise ValueError('Incomplete unique native pairs in a completed result')
        output[sid] = {**row,**new,'status':'complete','pose_sha256':sha256(pose_path)}
    return output


def metric_summary(rows, members, metric, eligible=None):
    eligible = members if eligible is None else [s for s in members if s in eligible]
    values = [float(rows[s][metric]) for s in eligible if rows.get(s,{}).get('status')=='complete'
              and rows[s].get(metric) is not None and np.isfinite(rows[s][metric])]
    full = len(values)==len(eligible) and bool(eligible)
    return {'n_expected_eligible':len(eligible),'n_defined':len(values),
            'n_structurally_ineligible':len(members)-len(eligible),
            'mean':float(np.mean(values)) if full else None,
            'mean_defined_subset':float(np.mean(values)) if values else None,
            'median_defined_subset':float(np.median(values)) if values else None,
            'complete_eligible_denominator':full}


def group_summary(rows, members, reference, method):
    complete = [s for s in members if rows.get(s,{}).get('status')=='complete']
    result = {'n_expected_sequences':len(members),'n_complete_sequences':len(complete),
              'n_failed_or_missing_sequences':len(members)-len(complete),
              'n_failed_sequences':sum(rows.get(s,{}).get('status')=='failed' for s in members),
              'n_missing_sequences':sum(not rows.get(s) or rows[s].get('status')=='missing' for s in members),
              'expected_unique_pairs':16*len(members),'pairs_in_complete_sequences':16*len(complete),'metrics':{}}
    result['reported_partial_successful_pairs']=sum(rows.get(s,{}).get('successful_pairs',0) for s in members if s not in complete)
    result['partial_pair_policy']='Partial pairs remain diagnostic; no partially observed sequence contributes to ranked full-sequence means.'
    for metric in METRICS:
        eligible = members
        if metric=='rotation_ratio': eligible=[s for s in members if reference[s]['gt_rotation_degrees']>EPS]
        if metric in ('path_ratio','ate_sim3_mm'): eligible=[s for s in members if reference[s]['gt_path_mm']>EPS]
        if method not in XL and metric in ('translation_error_mm','path_ratio','ate_sim3_mm','head_rpe_r','final_minus_head_rpe_r'): eligible=[]
        result['metrics'][metric] = metric_summary(rows,members,metric,eligible)
    gt_sum=sum(reference[s]['gt_rotation_degrees'] for s in members)
    pred_sum=sum(rows[s]['pred_rotation_degrees'] for s in complete)
    result['pooled_rotation_magnitude_ratio']={
        'value':pred_sum/gt_sum if len(complete)==len(members) and gt_sum>EPS else None,
        'estimand':'ratio of summed per-sequence mean magnitudes, distinct from mean individual rotation_ratio; fixed-camera predictions included if this group contains them',
        'zero_reference_denominator':gt_sum<=EPS}
    return result


def paired_summary(rows_a, rows_b, members, metric='rpe_r'):
    deltas = {}
    for sid in members:
        a,b = rows_a.get(sid,{}),rows_b.get(sid,{})
        if a.get('status')=='complete' and b.get('status')=='complete' and a.get(metric) is not None and b.get(metric) is not None:
            deltas[sid]=float(a[metric]-b[metric])
    values = list(deltas.values())
    return {'n_expected_matched_sequences':len(members),'n_complete_matched_sequences':len(values),
            'mean_difference':float(np.mean(values)) if len(values)==len(members) and values else None,
            'mean_complete_subset_difference':float(np.mean(values)) if values else None,
            'n_lower':sum(x < -1e-12 for x in values),'n_higher':sum(x > 1e-12 for x in values),
            'n_tied':sum(abs(x)<=1e-12 for x in values),'per_sequence_difference':deltas}


def cycle_groups(records):
    groups = {}
    for sid,r in records.items():
        tissue=r.get('tissue_program',{})
        if r['tissue_program_id']=='D00': label='static_control'
        elif not (tissue.get('period_verified_from_generator') and tissue.get('phase_coverage_verified_from_material_gt')):
            label='unverified_cycle'
        else: label=str(tissue.get('cycles_in_sampled_bounds','unknown'))+'_verified_analytical_cycles'
        groups.setdefault('tissue_cycle:'+label,[]).append(sid)
    return groups


def phase_summary(rows, records):
    """Descriptive per-sequence phase means; midpoints assign crossing pairs once."""
    buckets={};crossing=0;periodic_pairs=0
    for sid,r in records.items():
        t=r.get('tissue_program',{})
        if not (t.get('period_verified_from_generator') and t.get('phase_coverage_verified_from_material_gt')): continue
        frequency=t.get('frequency_hz');phase=t.get('phase_radians')
        if frequency is None or phase is None or frequency<=0: continue
        phase_cycles=np.asarray(r['timestamps_seconds'])*frequency+phase/(2*np.pi)
        middle=(phase_cycles[:-1]+phase_cycles[1:])/2
        crossing += int(np.sum(np.floor(phase_cycles[:-1]+1e-10)!=np.floor(phase_cycles[1:]-1e-10)))
        periodic_pairs += len(middle)
        assignments={'phase_quartile':np.floor((middle%1)*4).astype(int)+1,
                     'cycle_index':np.floor(middle).astype(int)+1}
        for field, labels in assignments.items():
            for label in np.unique(labels):
                key=field+':'+str(label);mask=labels==label
                bucket=buckets.setdefault(key,{'expected':[],'pairs':0,'values':[]})
                bucket['expected'].append(sid);bucket['pairs']+=int(mask.sum())
                if rows.get(sid,{}).get('status')=='complete':
                    bucket['values'].append(float(np.mean(np.asarray(rows[sid]['pair_rotation_error'])[mask])))
    return {'interpretation':'Descriptive camera-pose error conditioned on analytical respiratory phase; each sequence first averaged within bin. No tissue-accuracy claim or independent-pair inference.',
            'pair_assignment':'midpoint phase; every periodic pair counted once per partition; cycle-boundary-spanning pairs are not split',
            'periodic_unique_pairs':periodic_pairs,'pairs_spanning_cycle_boundary':crossing,
            'bins':{k:{'n_expected_sequences':len(v['expected']),'n_complete_sequences':len(v['values']),
                       'expected_pairs':v['pairs'],'mean_sequence_rpe_r':float(np.mean(v['values'])) if v['values'] and len(v['values'])==len(v['expected']) else None,
                       'mean_complete_subset_rpe_r':float(np.mean(v['values'])) if v['values'] else None} for k,v in buckets.items()}}


def aggregate(manifest,protocol,protocol_hash,manifest_hash,runs,reference_verified):
    records=validate_design(manifest,protocol,protocol_hash)
    references={s:same_input(r,reference_verified[s]) for s,r in records.items()}
    reference={};identity={}
    for sid,gt in references.items():
        row,_=score_pose(gt,np.tile(np.eye(4),(16,1,1)))
        reference[sid]=row
        identity[sid]={**score_rotation_only(gt,np.tile(np.eye(4),(16,1,1))),'status':'complete'}
    groups={'all':list(records)}
    for field in ('mesh_id','condition','camera_program_id','tissue_program_id','source_anatomy_id'):
        for value in sorted({str(r.get(field,'unknown')) for r in records.values()}):
            groups[field+':'+value]=[s for s,r in records.items() if str(r.get(field,'unknown'))==value]
    groups['motion:moving']=[s for s,r in reference.items() if r['gt_rotation_degrees']>EPS or r['gt_path_mm']>EPS]
    groups['motion:fixed']=[s for s in records if s not in groups['motion:moving']]
    groups['reference_translation:nonzero']=[s for s,r in reference.items() if r['gt_path_mm']>EPS]
    groups['reference_translation:zero']=[s for s in records if s not in groups['reference_translation:nonzero']]
    groups.update(cycle_groups(records))
    primitives={p['camera_program_id']:p['primitive'] for p in protocol['design']['camera_programs']}
    primitives['P00']='static'
    for primitive in sorted(set(primitives.values())):
        groups['camera_primitive:'+primitive]=[s for s,r in records.items() if primitives[r['camera_program_id']]==primitive]
    for mesh in protocol['split']['target_new_mesh_ids']:
        for motion in ('moving','fixed'):
            groups[f'mesh_motion:{mesh}:{motion}']=[s for s in groups['motion:'+motion] if records[s]['mesh_id']==mesh]
    if len(groups['motion:moving'])!=36 or len(groups['motion:fixed'])!=4:
        raise ValueError('Actual GT moving/fixed classification differs from frozen40 design')
    if len(groups['reference_translation:nonzero'])!=24:
        raise ValueError('Actual GT translation count differs: P02/P05 and fixed camera must have zero paths')
    all_rows={'identity':identity};provenance={}
    seen_checkpoints={}
    for method,run in runs.items():
        checkpoint=run['provenance']['checkpoint_sha256']
        if checkpoint in seen_checkpoints:
            raise ValueError('Same checkpoint supplied twice as distinct methods: '+method+' / '+seen_checkpoints[checkpoint])
        seen_checkpoints[checkpoint]=method
        all_rows[method]=audited_rows(method,run,records,references)
        provenance[method]=run['provenance']
    for method in METHODS: all_rows.setdefault(method,{})
    primary_methods=[m for m in METHODS if m!='reloc3r512']
    report={'status':'complete_primary_pose_comparison' if all(all_rows[m].get(s,{}).get('status')=='complete' for m in primary_methods for s in records) else 'incomplete_primary_pose_comparison',
            'all_requested_methods_complete':all(all_rows[m].get(s,{}).get('status')=='complete' for m in METHODS for s in records),
            'analysis_contract':contract(protocol),'protocol_sha256':protocol_hash,'manifest_sha256':manifest_hash,
            'dense_results_status':'not_loaded; only corrected horizon/visibility-validated dense outputs could support physical flow/depth conclusions',
            'provenance':provenance,'method_results':{},'paired_method_contrasts':{},'tissue_interventions':{},
            'reference_audit':{'moving_sequences':len(groups['motion:moving']),'fixed_sequences':len(groups['motion:fixed']),
              'nonzero_translation_sequences':len(groups['reference_translation:nonzero']),
              'source_anatomy_ids':sorted({str(r.get('source_anatomy_id')) for r in records.values()}),
              'metrics_and_denominators':reference}}
    for method,rows in all_rows.items():
        summaries={g:group_summary(rows,members,reference,method) for g,members in groups.items()}
        # Moving factorial means are balanced by design (2 meshes x 6 programs x D00/D01/D02).
        report['method_results'][method]={'available':method=='identity' or method in runs,'groups':summaries,
            'balanced_moving_factorial':{'factor_cells':36,'factors':'2 meshes x 6 camera programs x 3 tissue levels, one sequence per cell',
                'summary':summaries['motion:moving']},
            'phase_diagnostics':phase_summary(rows,records),'per_sequence':rows}
    contrasts=[('repaired','control'),('control','original'),('repaired','original'),('streamvggt','vggt'),
               ('repaired','vggt'),('repaired','streamvggt'),('repaired','reloc3r512'),('vggt','identity'),('reloc3r512','identity')]
    for first,second in contrasts:
        report['paired_method_contrasts'][first+'_minus_'+second]={
            'metric':'rpe_r_degrees','negative_means':'lower error for '+first,
            'groups':{g:paired_summary(all_rows[first],all_rows[second],members) for g,members in groups.items()},
            'inference_limit':'descriptive matched differences; no independent frame, patient, seed or architecture-only causal inference'}
    twins=[]
    for sid,r in records.items():
        if r['condition']!='both':continue
        control=r['counterfactual_camera_only_sequence'];base=records[control]
        for key in ('frame_ids','timestamps_seconds','gt_camera_trace_sha256','intrinsic','mesh_id','camera_program_id'):
            if r[key]!=base[key]:raise ValueError('Tissue intervention changes frozen camera/time/K: '+sid+' '+key)
        if not np.allclose(references[sid],references[control],rtol=0,atol=1e-10):
            raise ValueError('Tissue intervention GT camera trace differs')
        twins.append((sid,control))
    if len(twins)!=24 or len({c for _,c in twins})!=12:raise ValueError('Wrong intervention denominators')
    for method,rows in all_rows.items():
        changes={s:{**rows[s],'rpe_r':rows[s]['rpe_r']-rows[c]['rpe_r']} for s,c in twins
                 if rows.get(s,{}).get('status')=='complete' and rows.get(c,{}).get('status')=='complete'}
        coupled=[s for s,_ in twins]
        strata={'all':coupled}
        for field in ('mesh_id','camera_program_id','tissue_program_id'):
            for value in sorted({records[s][field] for s in coupled}):
                strata[field+':'+value]=[s for s in coupled if records[s][field]==value]
        per_control={c:float(np.mean([changes[s]['rpe_r'] for s,cc in twins if cc==c]))
                     for c in sorted({c for _,c in twins}) if all(s in changes for s,cc in twins if cc==c)}
        report['tissue_interventions'][method]={'direction':'coupled minus matched camera-only RPE-r',
            'n_expected_pairs':24,'n_unique_camera_controls':12,'control_reuse':2,
            'groups':{g:metric_summary(changes,members,'rpe_r') for g,members in strata.items()},
            'per_control_mean_across_two_tissues':per_control,
            'balanced_control_mean':float(np.mean(list(per_control.values()))) if len(per_control)==12 else None,
            'identical_rgb_twins':[s for s,c in twins if records[s]['rgb_sha256']==records[c]['rgb_sha256']],
            'dependency_note':'24 contrasts reuse12 controls; per-control reductions are descriptive, not independent camera/anatomy replicates.'}
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',type=Path,default=Path(__file__).with_name('independent_validation_protocol.json'))
    p.add_argument('--manifest',type=Path)
    p.add_argument('--reference-verified',type=Path,help='Complete verified_manifest.json containing frozen GT camera arrays')
    p.add_argument('--run',action='append',default=[],metavar='METHOD=DIRECTORY')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--describe-only',action='store_true',help='Write only the protocol/expected-output contract, no result values')
    a=p.parse_args();protocol=json.loads(a.protocol.read_text(encoding='utf-8'))
    if a.describe_only:
        report=contract(protocol)
    else:
        if not a.manifest or not a.reference_verified:p.error('--manifest and --reference-verified are required for results')
        manifest=json.loads(a.manifest.read_text(encoding='utf-8'));runs={}
        for item in a.run:
            method,sep,directory=item.partition('=')
            if not sep or method not in set(METHODS)-{'identity'} or method in runs:p.error('Unknown/duplicate method in --run '+item)
            runs[method]=load_run(method,directory,sha256(a.manifest),protocol)
        refs=json.loads(a.reference_verified.read_text(encoding='utf-8'))['sequences']
        report=aggregate(manifest,protocol,sha256(a.protocol),sha256(a.manifest),runs,refs)
        report['reference_verified_sha256']=sha256(a.reference_verified)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    report['aggregator_sha256']=sha256(__file__)
    write_json(a.output,report)
    if not a.describe_only:
        lines=['New-region pose comparison: '+report['status'],
               'Matched frozen design: 40 sequences; 16 unique pairs each; two c2 regional meshes, six camera programs.',
               'All values below use complete-sequence denominators. Missing full-set means remain unavailable.']
        for method in METHODS:
            groups=report['method_results'][method]['groups'];all_group=groups['all'];moving=groups['motion:moving'];fixed=groups['motion:fixed']
            def show(value):return 'unavailable' if value is None else f'{value:.8f}'
            lines.append(f"{method}: completed {all_group['n_complete_sequences']}/40; RPE all/moving/fixed="+
                         '/'.join(show(g['metrics']['rpe_r']['mean']) for g in [all_group,moving,fixed])+
                         '; moving magnitude ratio='+show(moving['metrics']['rotation_ratio']['mean']))
        lines.extend(report['analysis_contract']['comparison_limits'])
        a.output.with_suffix('.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'output':str(a.output)}))


if __name__=='__main__':main()
