"""Audit actual corrected-dense journals and produce stratified/temporal summaries.

No models are run and no values are filled in for absent or failed experiments.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from native_cycle_core import aggregate_pairs, combine_stats, digest_json, sha256_file, write_json
from new_dense_metrics import DENSE_PROTOCOL
from evaluate_pose_manifest import score_pose

METHODS = ('original','control','repaired')
CORE = ('observed_flow_epe_px','physical_camera_flow_epe_px','physical_tissue_flow_epe_px',
        'scene_magnitude_mae_mm','scene_magnitude_mm','gt_scene_magnitude_mm',
        'depth_source_valid_rmse_mm','rpe_rotation_degrees')

def number_close(a,b):
    return a is b if a is None or b is None else bool(np.isclose(a,b,atol=1e-10,rtol=1e-10))

def read_run(path, manifest, protocol_hash):
    path=Path(path);report=json.loads(path.read_text(encoding='utf-8'));p=report['provenance']
    if report['schema']!='egorecon-new-region-corrected-dense-v1' or p['metric_protocol']!=DENSE_PROTOCOL:
        raise ValueError('Not a corrected, gauge-safe dense report')
    if p['manifest_sha256']!=manifest['manifest_sha256'] or p['protocol_sha256']!=protocol_hash:
        raise ValueError('Dense run input manifest/protocol differs')
    if set(report['sequences'])!=set(manifest['sequences']):
        raise ValueError('Run omits declared sequences')
    journal=path.parent/report['windows_jsonl']
    if sha256_file(journal)!=report['windows_jsonl_sha256']:
        raise ValueError('Journal bytes changed')
    windows=[json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines() if line.strip()]
    pairs={s:{} for s in manifest['sequences']};seen=set()
    for window in windows:
        sid=window['sequence_id'];wi=window['window_id'];key=(sid,wi)
        if key in seen:raise ValueError('Repeated window')
        seen.add(key);sequence=manifest['sequences'][sid]
        expected=next(w for w in sequence['windows'] if w['window_id']==wi)
        for field in ('frame_ids','timestamp_seconds','owned_pair_indices'):
            if window[field]!=expected[field]:raise ValueError('Changed window input or ownership')
        if window['status']!='complete':continue
        if [r['pair_index'] for r in window['pairs']]!=expected['pair_indices']:
            raise ValueError('Incomplete claimed-successful window')
        for row in window['pairs']:
            pi=row['pair_index'];target=sequence['pairs'][pi]
            if row['frame_ids']!=target['frame_ids'] or row['timestamp_seconds']!=target['timestamp_seconds']:
                raise ValueError('Per-pair timestamps/indices differ')
            if row['owned']!=(pi in expected['owned_pair_indices']):raise ValueError('Ownership differs')
            if any('scene_flow_epe' in k for k in row['metrics']):raise ValueError('Directional EPE must be withheld')
            if row['owned']:
                if pi in pairs[sid]:raise ValueError('Duplicate pair')
                pairs[sid][pi]=row
    for sid,row in report['sequences'].items():
        recovered=aggregate_pairs(list(pairs[sid].values()))
        if row['status']=='complete' and (len(pairs[sid])!=16 or row['unique_pairs_scored']!=16):
            raise ValueError('A completed sequence lacks all 16 pairs')
        if row['status']=='complete':
            if set(recovered['metrics'])!=set(row['metrics']):raise ValueError('Different metric names')
            for metric,stat in recovered['metrics'].items():
                for key in ('sum','expected','valid','invalid_gt','invalid_pred','masked_out','value'):
                    if not number_close(stat[key],row['metrics'][metric][key]):
                        raise ValueError('Sequence statistic does not reconstruct: '+sid+' '+metric+' '+key)
        row['scene_magnitude_ratio']=None
        pn=row.get('metrics',{}).get('scene_magnitude_mm',{}).get('value')
        gn=row.get('metrics',{}).get('gt_scene_magnitude_mm',{}).get('value')
        tissue_id=manifest['sequences'][sid]['metadata'].get('tissue_program_id')
        if (tissue_id in ('D01','D02') and row['status']=='complete'
                and pn is not None and gn is not None and gn>1e-7):
            row['scene_magnitude_ratio']=pn/gn
    return {'report':report,'pairs':pairs,'input_sha256':sha256_file(path),'journal_sha256':sha256_file(journal)}

def summarize_group(run, members, metric):
    rows=run['report']['sequences'];values=[];stats=[]
    for sid in members:
        row=rows[sid];stat=row.get('metrics',{}).get(metric)
        if stat:stats.append(stat)
        value=stat.get('value') if stat else None
        if row['status']=='complete' and value is not None and np.isfinite(value):values.append(value)
    good=len(values)==len(members) and bool(members)
    return {'mean_sequence_value':float(np.mean(values)) if good else None,
            'mean_defined_subset':float(np.mean(values)) if values else None,
            'sequences_expected':len(members),'sequences_valid':len(values),
            'pixel_denominators':{k:sum(s[k] for s in stats) for k in ['expected','valid','invalid_gt','invalid_pred','masked_out']}}

def groups_for(manifest):
    records=manifest['sequences'];groups={'all':list(records)}
    for field in ('mesh_id','camera_program_id','tissue_program_id','version','source_anatomy_id'):
        for value in sorted({str(s['metadata'].get(field)) for s in records.values()}):
            groups[field+':'+value]=[sid for sid,s in records.items() if str(s['metadata'].get(field))==value]
    for moving in [True,False]:
        groups['motion:'+('moving' if moving else 'fixed')]=[sid for sid,s in records.items()
            if (s['metadata']['version'] in ('both','camera_only'))==moving]
    for cycles in [0,2,3]:
        groups['analytical_cycles:'+str(cycles)]=[sid for sid,s in records.items()
            if np.isclose(s['coverage'].get('available_tissue_cycles') or 0,cycles,atol=1e-8)]
    return groups

def phase_bins(run, manifest):
    buckets={}
    for sid,sequence in manifest['sequences'].items():
        md=sequence['metadata'];tissue=md.get('tissue_program') or {};frequency=tissue.get('frequency_hz')
        if md['tissue_program_id']=='D00' or not frequency:continue
        if not tissue.get('period_verified_from_generator'):
            raise ValueError('Cannot label phase bins without verified generator frequency')
        phase=tissue.get('phase_radians')
        if phase is None:
            origin=tissue.get('phase_origin_seconds')
            if origin is None:raise ValueError('Periodic metadata lacks verified phase origin')
            phase=-2*np.pi*frequency*origin
        mid=np.array([np.mean(p['timestamp_seconds']) for p in sequence['pairs']])
        cycles=mid*frequency+phase/(2*np.pi)
        for partition,labels in [('quartile',np.floor((cycles%1)*4).astype(int)+1),('cycle',np.floor(cycles).astype(int)+1)]:
            for label in np.unique(labels):
                key=md['tissue_program_id']+':'+partition+':'+str(label)
                selected=np.flatnonzero(labels==label).tolist();bucket=buckets.setdefault(key,{'expected_sequences':0,'expected_pairs':0,'values':{m:[] for m in CORE}})
                bucket['expected_sequences']+=1;bucket['expected_pairs']+=len(selected)
                if run['report']['sequences'][sid]['status']!='complete':continue
                for metric in CORE:
                    stats=[run['pairs'][sid][pi]['metrics'][metric] for pi in selected if pi in run['pairs'][sid]]
                    if len(stats)!=len(selected):continue
                    value=combine_stats(stats)['value']
                    if value is not None:bucket['values'][metric].append(value)
    return {key:{'expected_sequences':b['expected_sequences'],'expected_pairs':b['expected_pairs'],
        'metrics':{m:{'mean_sequence_value':float(np.mean(v)) if len(v)==b['expected_sequences'] and v else None,
                     'complete_sequences':len(v)} for m,v in b['values'].items()}} for key,b in buckets.items()}

def audit_pose_consistency(run, pose_directory, manifest, bridge, native_manifest_file_sha256, tolerance=1e-5):
    """Rescore saved direct-nine-frame matrices against the dense journal.

    The byte/GT bridge must be run once where source NPZ files are available.
    It is then hash-bound to both manifests, so this audit also runs offline.
    """
    directory=Path(pose_directory)
    provenance=json.loads((directory/'provenance.json').read_text(encoding='utf-8'))
    records=json.loads((directory/'per_sequence.json').read_text(encoding='utf-8'))
    verified=json.loads((directory/'verified_manifest.json').read_text(encoding='utf-8'))['sequences']
    if (bridge.get('status')!='matched' or bridge.get('matched_sequences')!=40
            or bridge.get('matched_unique_pairs')!=640
            or bridge.get('external_manifest_sha256')!=provenance['manifest_sha256']
            or bridge.get('native_cycle_manifest_file_sha256')!=native_manifest_file_sha256):
        raise ValueError('A successful hash-bound 40-sequence pose/dense input bridge is required')
    dense_prov=run['report']['provenance']
    if provenance['checkpoint_sha256']!=dense_prov['checkpoint_sha256'] or provenance['precision']!=dense_prov['precision']:
        raise ValueError('Pose/dense checkpoint or precision differs')
    if provenance.get('context')!=9 or provenance.get('gt_used_for_model_input') is not False:
        raise ValueError('Pose context/input protocol differs')
    checked=0;failures=[];maxima={'rpe_rotation_degrees':0.,'pred_rotation_degrees':0.,'gt_rotation_degrees':0.}
    pose_hashes={}
    for sid,sequence in manifest['sequences'].items():
        r=records.get(sid,{});dense=run['report']['sequences'][sid]
        if r.get('status')!='complete' or dense['status']!='complete':
            failures.append({'sequence_id':sid,'reason':'incomplete counterpart'});continue
        ref=verified[sid]
        pairs=sequence['pairs'];ids=[p['frame_ids'][0] for p in pairs]+[pairs[-1]['frame_ids'][1]]
        rgb=[p['rgb_k_sha256'] for p in pairs]+[pairs[-1]['rgb_next_sha256']]
        times=[p['timestamp_seconds'][0] for p in pairs]+[pairs[-1]['timestamp_seconds'][1]]
        if ref['frame_ids']!=ids or ref['rgb_sha256']!=rgb or ref['timestamps_seconds']!=times:
            raise ValueError('Pose/dense inputs or time samples differ')
        path=directory/r['pose_file'];pose_hashes[sid]=sha256_file(path)
        with np.load(path,allow_pickle=False) as z:relative=z['relative']
        metrics,_=score_pose(np.asarray(ref['gt_c2w']),relative)
        if not np.allclose(metrics['pair_rotation_error'],r['pair_rotation_error'],atol=1e-9,rtol=1e-9):
            raise ValueError('Pose saved arrays do not reproduce its own report')
        for pi in range(16):
            for journal_key,pose_key in [('rpe_rotation_degrees','pair_rotation_error'),
                    ('pred_rotation_degrees','pair_pred_rotation'),('gt_rotation_degrees','pair_gt_rotation')]:
                value=run['pairs'][sid][pi]['metrics'][journal_key]['value']
                if value is None:
                    failures.append({'sequence_id':sid,'pair':pi,'metric':journal_key,'reason':'undefined dense pose metric'});continue
                delta=abs(value-metrics[pose_key][pi]);maxima[journal_key]=max(maxima[journal_key],delta)
                if delta>tolerance:
                    failures.append({'sequence_id':sid,'pair':pi,'metric':journal_key,'absolute_difference':delta})
            checked+=1
    return {'status':'matched' if not failures and checked==640 else 'mismatch',
        'expected_pairs':640,'checked_pairs':checked,'absolute_tolerance_degrees':tolerance,
        'maximum_absolute_difference_degrees':maxima,'failure_count':len(failures),'first_failures':failures[:30],
        'pose_file_sha256':pose_hashes,'pose_provenance_sha256':sha256_file(directory/'provenance.json'),
        'entrypoint_difference':'pose passes all 9 images directly; dense passes 8 sources plus image_next[-1]; verified model concatenates the same ninth frame and uses intrinsic[:,0].',
        'interpretation':'Matched permits descriptive joint figures; mismatch requires investigation and separate reporting, not GT-tuned corrections.'}

def summarize(manifest, protocol_hash, runs):
    groups=groups_for(manifest);report={'schema':'egorecon-new-dense-summary-v1','protocol_sha256':protocol_hash,
        'manifest_sha256':manifest['manifest_sha256'],'metric_protocol':DENSE_PROTOCOL,
        'expected_sequences':40,'expected_unique_pairs_per_method':640,'method_results':{},'paired_method_differences':{},
        'phase_assignment':'Actual pair midpoints; no interpolated/replicated endpoints. Per-pair values pool visible pixels, then average sequences at the same time.',
        'statistical_limit':'Descriptive two-region/one-source-anatomy results; no frame/pixel population intervals.'}
    for method,run in runs.items():
        rows=run['report']['sequences'];metrics=sorted({k for r in rows.values() for k in r['metrics']})
        out={'input_sha256':run['input_sha256'],'journal_sha256':run['journal_sha256'],
             'checkpoint_sha256':run['report']['provenance']['checkpoint_sha256'],
             'sequences_complete':sum(r['status']=='complete' for r in rows.values()),
             'unique_pairs_scored':sum(r['unique_pairs_scored'] for r in rows.values()),
             'groups':{},'temporal_curves':{},'phase_bins':phase_bins(run,manifest),'per_sequence':rows}
        for name,members in groups.items():
            periodic=[s for s in members if manifest['sequences'][s]['metadata'].get('tissue_program_id') in ('D01','D02')]
            ratios=[rows[s]['scene_magnitude_ratio'] for s in periodic if rows[s].get('scene_magnitude_ratio') is not None]
            out['groups'][name]={'sequences_expected':len(members),
                'sequences_complete':sum(rows[s]['status']=='complete' for s in members),
                'sequences_failed_or_incomplete':[s for s in members if rows[s]['status']!='complete'],
                'metrics':{metric:summarize_group(run,members,metric) for metric in metrics},
                'scene_magnitude_ratio_mean_defined':float(np.mean(ratios)) if ratios else None,
                'scene_magnitude_ratio_defined_sequences':len(ratios),
                'scene_magnitude_ratio_expected_periodic_sequences':len(periodic),
                'scene_magnitude_ratio_static_sequences_excluded':len(members)-len(periodic),
                'ratio_limit':'Only prospectively periodic D01/D02 sequences are eligible. D00/camera-only is structurally excluded even when EXR noise exceeds 1e-7 mm. Periodic GT <=1e-7 or missing predictions remain undefined.'}
        for tissue in ['D01','D02']:
            for condition in ['periodic_all','both','tissue_only']:
                members=[s for s,r in manifest['sequences'].items() if r['metadata']['tissue_program_id']==tissue
                    and (condition=='periodic_all' or r['metadata']['version']==condition)]
                points=[]
                for pi in range(16):
                    mids=[np.mean(manifest['sequences'][s]['pairs'][pi]['timestamp_seconds']) for s in members]
                    if not np.allclose(mids,mids[0],atol=1e-12,rtol=0):raise ValueError('Incompatible time grids')
                    point={'pair_index':pi,'time_midpoint_seconds':float(mids[0]),'expected_sequences':len(members),'metrics':{}}
                    for metric in CORE:
                        vals=[]
                        for sid in members:
                            pair=run['pairs'][sid].get(pi);v=pair['metrics'][metric]['value'] if pair else None
                            if rows[sid]['status']=='complete' and v is not None:vals.append(v)
                        point['metrics'][metric]={'value':float(np.mean(vals)) if len(vals)==len(members) and vals else None,
                            'sequences_valid':len(vals)}
                    points.append(point)
                out['temporal_curves'][tissue+':'+condition]=points
        report['method_results'][method]=out
    # References are a protocol invariant, never a method-dependent ranking.
    for name in runs:
        for other in runs:
            if name>=other:continue
            for sid in manifest['sequences']:
                a,b=runs[name],runs[other]
                common=set(a['pairs'][sid])&set(b['pairs'][sid])
                for pi in common:
                    for metric,stat in a['pairs'][sid][pi]['metrics'].items():
                        if not metric.startswith(('gt_','zero_')):continue
                        target=b['pairs'][sid][pi]['metrics'][metric]
                        if stat!=target:raise ValueError('Reference/zero baselines changed across methods')
    for first,second in [('repaired','control'),('control','original'),('repaired','original')]:
        if first not in runs or second not in runs:continue
        contrast={}
        for group,members in groups.items():
            contrast[group]={}
            for metric in CORE:
                delta=[]
                for sid in members:
                    a=runs[first]['report']['sequences'][sid];b=runs[second]['report']['sequences'][sid]
                    va=a.get('metrics',{}).get(metric,{}).get('value');vb=b.get('metrics',{}).get(metric,{}).get('value')
                    if a['status']==b['status']=='complete' and va is not None and vb is not None:delta.append(va-vb)
                contrast[group][metric]={'mean_difference':float(np.mean(delta)) if len(delta)==len(members) and delta else None,
                    'complete_matched_sequences':len(delta),'expected_sequences':len(members)}
        report['paired_method_differences'][first+'_minus_'+second]=contrast
    report['status']='complete' if len(runs)==3 and all(x['sequences_complete']==40 for x in report['method_results'].values()) else 'incomplete'
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--run',action='append',default=[],metavar='METHOD=REPORT.json')
    p.add_argument('--pose-run',action='append',default=[],metavar='METHOD=POSE_DIRECTORY')
    p.add_argument('--pose-input-bridge',type=Path,help='Successful 40/640 audit_external_native_manifest.py output')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    manifest=json.loads(a.manifest.read_text(encoding='utf-8'));check=dict(manifest);claimed=check.pop('manifest_sha256')
    if digest_json(check)!=claimed:raise ValueError('Native manifest changed')
    if len(manifest['sequences'])!=40:raise ValueError('Expected corrected new40 native manifest')
    runs={};h=sha256_file(a.protocol)
    for value in a.run:
        method,sep,path=value.partition('=')
        if not sep or method not in METHODS or method in runs:raise ValueError('Unknown/duplicate method')
        run=read_run(path,manifest,h)
        if run['report']['provenance']['frozen_model_id']!=method:raise ValueError('Frozen model label differs')
        runs[method]=run
    result=summarize(manifest,h,runs);result['summarizer_sha256']=sha256_file(__file__)
    result['pose_entrypoint_consistency']={'status':'not_checked','methods':{}}
    if a.pose_run:
        if not a.pose_input_bridge:p.error('--pose-input-bridge required with --pose-run')
        bridge=json.loads(a.pose_input_bridge.read_text(encoding='utf-8'));checks={}
        for value in a.pose_run:
            method,sep,path=value.partition('=')
            if not sep or method not in runs or method in checks:raise ValueError('Unknown/duplicate pose-run method')
            checks[method]=audit_pose_consistency(runs[method],path,manifest,bridge,sha256_file(a.manifest))
        result['pose_entrypoint_consistency']={'status':'matched' if len(checks)==3 and all(c['status']=='matched' for c in checks.values()) else 'incomplete_or_mismatch',
            'input_bridge_sha256':sha256_file(a.pose_input_bridge),'methods':checks}
    write_json(a.output,result);print(json.dumps({'status':result['status'],'output':str(a.output)}))
    if a.pose_run and result['pose_entrypoint_consistency']['status']!='matched':raise SystemExit(2)

if __name__=='__main__':main()
