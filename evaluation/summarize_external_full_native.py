"""Audit seven methods on the same existing 100-sequence native pose protocol.

External saved poses are rescored; XL means are reconstructed from frozen-owned
window journals. No old sparse24 values or invalid dense labels enter this file.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from evaluate_pose_manifest import sha256, write_json
from evaluate_external_native_pose import score_rotation_only
from native_cycle_core import digest_json, aggregate_pairs, plan_windows
from summarize_native_pose import native_trajectory_groups, mean_complete, signs


METHODS=['identity','original','control','repaired','vggt','streamvggt','reloc3r512']
LABELS={'identity':'Identity','original':'Original','control':'Control','repaired':'Repaired',
        'vggt':'VGGT-1B','streamvggt':'StreamVGGT','reloc3r512':'Reloc3r-512'}
XL_TAGS={'original':'original100k','control':'control1000','repaired':'repaired1000'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def assert_same(values,expected,label,atol=1e-9):
    a,b=np.asarray(values,dtype=float),np.asarray(expected,dtype=float)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.allclose(a,b,atol=atol,rtol=1e-9):
        raise ValueError('Mismatch: '+label)
    return float(np.max(np.abs(a-b))) if a.size else 0.


def bridge_inputs(external,cycle,receipt,external_hash,cycle_file_hash):
    if receipt['status']!='matched' or receipt['matched_sequences']!=100 or receipt['matched_unique_pairs']!=6300:
        raise ValueError('Full native source-byte/GT bridge has not passed')
    if receipt['external_manifest_sha256']!=external_hash or receipt['native_cycle_manifest_file_sha256']!=cycle_file_hash:
        raise ValueError('Bridge receipt is for different input artifacts')
    if cycle['manifest_sha256']!=digest_json({k:v for k,v in cycle.items() if k!='manifest_sha256'}):
        raise ValueError('Cycle manifest content digest changed')
    if set(external['sequences'])!=set(cycle['sequences']) or len(cycle['sequences'])!=100:
        raise ValueError('Native sequence sets differ')
    if external.get('failures') or external.get('failed_sequence_count',0):raise ValueError('Failed input manifest')
    for sid,old in cycle['sequences'].items():
        row=external['sequences'][sid];pairs=old['pairs']
        ids=[p['frame_ids'][0] for p in pairs]+[pairs[-1]['frame_ids'][1]]
        rgb=[p['rgb_k_sha256'] for p in pairs]+[pairs[-1]['rgb_next_sha256']]
        if ids!=list(range(0,1009,16)) or row['frame_ids']!=ids or row['rgb_sha256']!=rgb:
            raise ValueError('Frame/image identity differs: '+sid)
        assert_same(row['timestamps_seconds'],np.array(ids)/30,sid+' timestamps',atol=1e-12)
        if receipt['sequences'][sid]['gt_trace_hash']!=row['gt_camera_trace_sha256']:
            raise ValueError('Fresh external GT hash differs from source-byte bridge')


def xl_rows(directory,cycle):
    methods={};audits={}
    for method,tag in XL_TAGS.items():
        path=directory/(tag+'.json');report=read(path);journal=directory/(tag+'_windows.jsonl')
        if report['status']!='complete' or report['provenance']['evaluation_scope']!='pose_only':
            raise ValueError('XL run incomplete or contains legacy dense metrics')
        if report['provenance']['manifest_sha256']!=cycle['manifest_sha256']:
            raise ValueError('XL run manifest differs')
        if sha256(journal)!=report['windows_jsonl_sha256']:raise ValueError('XL window journal SHA differs')
        owned={s:[] for s in cycle['sequences']};window_ids={s:[] for s in owned};context_count=0
        with journal.open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line);sid=row['sequence_id'];plan=cycle['sequences'][sid]['windows'][row['window_id']]
                if row['status']!='complete' or row['frame_ids']!=plan['frame_ids'] or row['owned_pair_indices']!=plan['owned_pair_indices']:
                    raise ValueError('XL window/ownership mismatch')
                if [p['pair_index'] for p in row['pairs']]!=plan['pair_indices']:raise ValueError('XL pair order differs')
                selected=[p for p in row['pairs'] if p['owned']]
                if [p['pair_index'] for p in selected]!=plan['owned_pair_indices']:raise ValueError('XL owner changed')
                owned[sid].extend(selected);window_ids[sid].append(row['window_id']);context_count+=len(row['pairs'])
        methods[method]={};maximum=0.
        for sid,pairs in owned.items():
            if [p['pair_index'] for p in pairs]!=list(range(63)) or window_ids[sid]!=list(range(8)):
                raise ValueError('XL unique coverage failure')
            calculated=aggregate_pairs(pairs);declared=report['sequences'][sid]
            for metric,stat in calculated['metrics'].items():
                if stat['expected']!=63 or stat['valid']!=63 or stat['invalid_gt'] or stat['invalid_pred']:
                    raise ValueError('Invalid XL pose denominator')
                maximum=max(maximum,assert_same([stat['value']],[declared['metrics'][metric]['value']],sid+' '+metric))
            def vector(metric):return [p['metrics'][metric]['value'] for p in pairs]
            gt=vector('gt_rotation_degrees');pred=vector('pred_rotation_degrees');err=vector('rpe_rotation_degrees')
            methods[method][sid]={'status':'complete','rpe_r':float(np.mean(err)),
                'pair_rotation_error':err,'pair_gt_rotation':gt,'pair_pred_rotation':pred,
                'gt_rotation_degrees':float(np.mean(gt)),'pred_rotation_degrees':float(np.mean(pred)),
                'rotation_ratio':float(np.mean(pred)/np.mean(gt)) if np.mean(gt)>1e-7 else None,
                'translation_error_mm':calculated['metrics']['translation_error_mm']['value']}
        audits[method]={'status':'complete','sequences':100,'unique_pairs':6300,'windows':800,
            'context_pair_predictions':context_count,'failed_sequences':0,'invalid_unique_pairs':0,
            'max_journal_metric_residual':maximum,'checkpoint_sha256':report['provenance']['checkpoint_sha256'],
            'results_sha256':sha256(path),'windows_sha256':sha256(journal),'provenance':report['provenance']}
    return methods,audits


def external_rows(method,directory,manifest,manifest_hash,plan,reference_gt):
    report=read(directory/'results.json');verified=read(directory/'verified_manifest.json')['sequences']
    rows=report['sequences'];prov=report['provenance'];records=manifest['sequences']
    if report['status']!='complete' or set(rows)!=set(records) or len(rows)!=100:
        raise ValueError('External method is not complete on the full100 cohort')
    if prov['manifest_sha256']!=manifest_hash or prov['method']!=method:
        raise ValueError('External method/input provenance differs')
    task=next(t for t in plan['tasks'] if t['method']==('reloc3r' if method=='reloc3r512' else method))
    if prov['checkpoint_sha256']!=task['checkpoint_sha256']:raise ValueError('External weights changed after preflight')
    if prov.get('runner_sha256',prov.get('evaluator_sha256'))!=task['runner_sha256']:
        raise ValueError('External evaluator changed after frozen plan')
    if prov.get('context_frames')!=(2 if method=='reloc3r512' else 9):raise ValueError('External context differs')
    output={};maximum=0.;pose_hashes={};journal_hashes={};contexts=0
    for sid,record in records.items():
        row=rows[sid];v=verified[sid]
        if row['status']!='complete':raise ValueError('Failed external sequence retained; full mean unavailable')
        for key in ['frame_ids','timestamps_seconds','rgb_sha256','gt_camera_trace_sha256','frame_source_fields','intrinsic','source_files']:
            if record[key]!=v[key]:raise ValueError('Verified external input mismatch: '+sid+' '+key)
        gt=np.asarray(v['gt_c2w'],dtype=float)
        # Shared reflection changes the world gauge only; relative camera transforms must match the frozen generator.
        truth=np.linalg.inv(gt[1:])@gt[:-1]
        original=np.linalg.inv(reference_gt[sid][1:])@reference_gt[sid][:-1]
        maximum=max(maximum,assert_same(truth,original,sid+' full native GT',atol=1e-8))
        pose_path=(directory/row['pose_file']).resolve()
        if not pose_path.is_relative_to(directory.resolve()):raise ValueError('Pose path escapes run directory')
        with np.load(pose_path,allow_pickle=False) as data:
            relative=np.asarray(data['relative'],dtype=float)
            if method=='reloc3r512':
                maximum=max(maximum,assert_same(relative,np.linalg.inv(data['raw_second_to_first']),sid+' frozen Reloc3r inversion'))
        score=score_rotation_only(gt,relative)
        if score['pairs']!=63:raise ValueError('External pair count differs')
        for key in ['rpe_r','gt_rotation_degrees','pred_rotation_degrees','rotation_ratio']:
            if row[key] is None and score[key] is None:continue
            if row[key] is None or score[key] is None:raise ValueError('Undefined external ratio mismatch')
            maximum=max(maximum,assert_same([score[key]],[row[key]],sid+' '+key))
        for key in ['pair_rotation_error','pair_gt_rotation','pair_pred_rotation']:
            maximum=max(maximum,assert_same(score[key],row[key],sid+' '+key))
        if method=='reloc3r512':
            journal=directory/row['pairs_file'];entries=read(journal)['pairs']
            if [p['pair_index'] for p in entries]!=list(range(63)):raise ValueError('Reloc3r pair journal coverage differs')
            for i,p in enumerate(entries):
                if p['status']!='complete' or p['source_frame_ids']!=record['frame_ids'][i:i+2] or p['timestamps_seconds']!=record['timestamps_seconds'][i:i+2]:
                    raise ValueError('Reloc3r pair input differs')
            contexts+=len(entries)
        else:
            journal=directory/row['windows_file'];entries=read(journal)['windows'];all_owned=[]
            if len(entries)!=8:raise ValueError('External nine-frame window count differs')
            frozen_windows,_=plan_windows(63,8)
            for e,frozen in zip(entries,frozen_windows):
                ids=e['frame_indices'];owned=e['owned_pairs']
                frozen_ids=frozen['pair_indices']+[frozen['pair_indices'][-1]+1]
                if ids!=frozen_ids or owned!=frozen['owned_pair_indices']:
                    raise ValueError('External context/ownership differs from XL native windows')
                if e['source_frame_ids']!=[record['frame_ids'][i] for i in ids] or e['timestamps_seconds']!=[record['timestamps_seconds'][i] for i in ids]:
                    raise ValueError('External window input differs')
                saved=np.asarray(e['relative'],dtype=float)
                maximum=max(maximum,assert_same(relative[owned],saved[np.asarray(owned)-frozen['start_pair']],sid+' owned window prediction'))
                all_owned.extend(owned)
            if all_owned!=list(range(63)):raise ValueError('External tail ownership is not unique')
            contexts+=sum(len(e['frame_indices'])-1 for e in entries)
        pose_hashes[sid]=sha256(pose_path);journal_hashes[sid]=sha256(journal)
        output[sid]={**score,'status':'complete'}
    maximum=max(maximum,assert_same([np.mean([r['rpe_r'] for r in output.values()])],
                                    [report['groups']['all']['metrics']['rpe_r']['mean']],method+' aggregate mean'))
    return output,{'status':'complete','sequences':100,'unique_pairs':6300,'failed_sequences':0,'invalid_unique_pairs':0,
        'context_pair_predictions':contexts,'max_recompute_residual':maximum,'results_sha256':sha256(directory/'results.json'),
        'verified_manifest_sha256':sha256(directory/'verified_manifest.json'),'pose_sha256':pose_hashes,
        'journal_sha256':journal_hashes,'checkpoint_sha256':prov['checkpoint_sha256'],'provenance':prov}


def stats(rows,members):
    return {metric:mean_complete([rows[s].get(metric) for s in members]) for metric in
            ['rpe_r','gt_rotation_degrees','pred_rotation_degrees','rotation_ratio','translation_error_mm']}


def analyze(methods,groups,cycle,external,reference_gt):
    ids=list(cycle['sequences'])
    selected={'all':ids,'moving_camera':sum([g['members'] for g in groups if g['kind']=='moving'],[]),
              'fixed_camera':sum([g['members'] for g in groups if g['kind']=='fixed'],[]),
              'camera_only':[s for s in ids if cycle['sequences'][s]['metadata']['version']=='camera_only'],
              'coupled':[s for s in ids if cycle['sequences'][s]['metadata']['version']=='both']}
    if [len(selected[k]) for k in ['all','moving_camera','fixed_camera','camera_only','coupled']]!=[100,66,34,34,32]:
        raise ValueError('Predefined sequence strata changed')
    identity={}
    for sid in ids:
        gt=methods['original'][sid]['pair_gt_rotation'];n=len(gt)
        for method,rows in methods.items():assert_same(rows[sid]['pair_gt_rotation'],gt,sid+' cross-method GT amplitude')
        identity[sid]={'status':'complete','rpe_r':float(np.mean(gt)),'pair_rotation_error':gt,
            'pair_gt_rotation':gt,'pair_pred_rotation':[0.]*n,'gt_rotation_degrees':float(np.mean(gt)),
            'pred_rotation_degrees':0.,'rotation_ratio':0. if np.mean(gt)>1e-7 else None,'translation_error_mm':None}
    methods={'identity':identity,**methods}
    sequence={key:{'n_sequences':len(members),'unique_pairs':len(members)*63,
                  'methods':{m:stats(methods[m],members) for m in METHODS}} for key,members in selected.items()}
    group_stats=[]
    for group in groups:
        group_stats.append({**group,'methods':{m:stats(methods[m],group['members']) for m in METHODS}})
    moving=[g for g in group_stats if g['kind']=='moving']
    equal={m:{metric:mean_complete([g['methods'][m][metric]['value'] for g in moving]) for metric in
              ['rpe_r','gt_rotation_degrees','pred_rotation_degrees','rotation_ratio','translation_error_mm']} for m in METHODS}
    comparisons={}
    for first,second in [('repaired','control'),('control','original'),('repaired','original'),('streamvggt','vggt'),
                         ('repaired','vggt'),('repaired','streamvggt'),('repaired','reloc3r512')]:
        sub={}
        for name,members in selected.items():
            values=[methods[first][s]['rpe_r']-methods[second][s]['rpe_r'] for s in members]
            sub[name]={'mean':mean_complete(values),'signs':signs(values)}
        gvalues=[g['methods'][first]['rpe_r']['value']-g['methods'][second]['rpe_r']['value'] for g in moving]
        sub['equal_six_programs']={'mean':mean_complete(gvalues),'signs':signs(gvalues),'values':gvalues}
        comparisons[first+'_minus_'+second]=sub
    twins=[]
    for sid in selected['coupled']:
        camera=cycle['sequences'][sid]['metadata']['scene_id']+'__camera_only'
        a,b=external['sequences'][sid],external['sequences'][camera]
        for key in ['frame_ids','timestamps_seconds','intrinsic']:
            if a[key]!=b[key]:raise ValueError('Counterfactual camera/time/K differs')
        assert_same(reference_gt[sid],reference_gt[camera],'matched tissue camera',atol=1e-10)
        twins.append({'coupled':sid,'camera':camera,'identical_rgb':a['rgb_sha256']==b['rgb_sha256'],
                      'methods':{m:{'camera_rpe':methods[m][camera]['rpe_r'],'coupled_rpe':methods[m][sid]['rpe_r'],
                                    'delta_rpe':methods[m][sid]['rpe_r']-methods[m][camera]['rpe_r']} for m in METHODS}})
    if len(twins)!=32:raise ValueError('Expected all32 tissue-control pairs')
    intervention={m:{key:mean_complete([t['methods'][m][key] for t in twins]) for key in ['camera_rpe','coupled_rpe','delta_rpe']} for m in METHODS}
    for m in METHODS:intervention[m]['signs']=signs([t['methods'][m]['delta_rpe'] for t in twins])
    return {'methods':METHODS,'sequence_weighted':sequence,'full_trajectory_groups':group_stats,
        'equal_six_moving_programs':equal,'matched_method_contrasts':comparisons,
        'matched_tissue_interventions':{'n_pairs':32,'n_unique_camera_controls':len({t['camera'] for t in twins}),
            'identical64_RGB_twins':sum(t['identical_rgb'] for t in twins),'methods':intervention,'pairs':twins},
        'per_sequence':methods,'caveats':['All comparisons use the same held-out c2_cecum mesh and full native stride16 inputs; no new anatomy claim.',
            'The six full camera trajectories share four rotation traces; no frame-wise, anatomy-population or independent-seed confidence interval.',
            'XL/VGGT/StreamVGGT use nine-frame windows; Reloc3r uses two frames. Native preprocessing is method-specific.',
            'StreamVGGT cache is reset per window; method difference does not isolate streaming causality.',
            'External translation/path/ATE withheld; invalid legacy dense motion/depth accuracy is excluded.',
            'Sparse24 rankings are a different sampling protocol and do not appear in these numerical tables.']}


def write_tables(summary,out):
    def num(x,decimals=4):return '--' if x is None else f'{x:.{decimals}f}'
    def val(method,group,metric='rpe_r'):return summary['sequence_weighted'][group]['methods'][method][metric]['value']
    main=[r'\begin{table}[t]',r'\centering',
        r'\caption{Seven-method pose comparison on the same full native-duration inputs: 100 sequences, 63 unique stride-16 pairs each (33.6\,s). RPE-r is in degrees. Moving/fixed camera subsets contain 66/34 sequences; Prog. weights all six moving full-trajectory groups equally. Mag. is the moving-sequence mean predicted/reference rotation magnitude (\%). XL/VGGT/StreamVGGT use nine-frame windows; Reloc3r uses pairs.}',
        r'\label{tab:nativefull}',r'\footnotesize',r'\setlength{\tabcolsep}{2.4pt}',r'\renewcommand{\arraystretch}{1.10}',
        r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',r'Method & All & Moving & Fixed & Prog. & Mag. \\',r'\midrule']
    for m in METHODS:
        ratio=val(m,'moving_camera','rotation_ratio')
        main.append(' & '.join([LABELS[m],num(val(m,'all')),num(val(m,'moving_camera')),num(val(m,'fixed_camera')),
                               num(summary['equal_six_moving_programs'][m]['rpe_r']['value']),num(100*ratio if ratio is not None else None,1)])+r' \\')
    main += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (out/'native_seven_pose_table10.tex').write_text('\n'.join(main)+'\n',encoding='utf-8')
    paired=[r'\begin{table}[t]',r'\centering',
        r'\caption{Native pose error under tissue intervention. Camera-only and coupled descriptive subsets contain 34 and 32 sequences. The paired $\Delta$ uses the 32 matched camera-only controls and equals coupled minus camera-only RPE-r (degrees). Methods share the same input images for each sequence. Twin conditions share GT camera traces, timestamps and calibration; the tissue intervention changes image content.}',
        r'\label{tab:nativetissue}',r'\footnotesize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
        r'Method & Camera (34) & Coupled (32) & Matched cam. & $\Delta$ \\',r'\midrule']
    for m in METHODS:
        t=summary['matched_tissue_interventions']['methods'][m]
        paired.append(' & '.join([LABELS[m],num(val(m,'camera_only')),num(val(m,'coupled')),num(t['camera_rpe']['value']),num(t['delta_rpe']['value'])])+r' \\')
    paired += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (out/'native_seven_tissue_table.tex').write_text('\n'.join(paired)+'\n',encoding='utf-8')


def main():
    here=Path(__file__).resolve().parent;p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--external-root',type=Path,required=True)
    p.add_argument('--xl-root',type=Path,default=here/'native_pose_full_duration')
    p.add_argument('--legacy-groups',type=Path,default=here.parent/'evidence/test_independence_audit.json')
    p.add_argument('--snapshot',type=Path,default=here/'remote_source')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();root=a.external_root;cycle_path=a.xl_root/'native_manifest.json';cycle=read(cycle_path)
    manifest_path=root/'full_native_external_manifest.json';external=read(manifest_path);manifest_hash=sha256(manifest_path)
    receipt_path=root/'full_native_external_bridge_audit.json';plan_path=root/'external_full_native_plan.json'
    bridge_inputs(external,cycle,read(receipt_path),manifest_hash,sha256(cycle_path))
    groups,reference_gt=native_trajectory_groups(cycle,read(a.legacy_groups),a.snapshot)
    methods,audits=xl_rows(a.xl_root,cycle);plan=read(plan_path)
    if plan['manifest_sha256']!=manifest_hash:raise ValueError('Frozen execution plan manifest differs')
    for method in ['vggt','streamvggt','reloc3r512']:
        directory=root/('external_full_native_'+('reloc3r' if method=='reloc3r512' else method))
        methods[method],audits[method]=external_rows(method,directory,external,manifest_hash,plan,reference_gt)
    summary=analyze(methods,groups,cycle,external,reference_gt)
    summary.update(artifact_type='completed_seven_method_full_native_pose_comparison',
        audit=audits,source_sha256={'external_manifest':manifest_hash,'cycle_manifest':sha256(cycle_path),
        'bridge_receipt':sha256(receipt_path),'execution_plan':sha256(plan_path),'summarizer':sha256(__file__)})
    a.output_dir.mkdir(parents=True,exist_ok=True);write_json(a.output_dir/'native_seven_method_summary.json',summary);write_tables(summary,a.output_dir)
    compact={m:{'all':summary['sequence_weighted']['all']['methods'][m]['rpe_r']['value'],
                'moving':summary['sequence_weighted']['moving_camera']['methods'][m]['rpe_r']['value'],
                'fixed':summary['sequence_weighted']['fixed_camera']['methods'][m]['rpe_r']['value'],
                'equal_six':summary['equal_six_moving_programs'][m]['rpe_r']['value'],
                'moving_magnitude_ratio':summary['sequence_weighted']['moving_camera']['methods'][m]['rotation_ratio']['value']} for m in METHODS}
    write_json(a.output_dir/'native_seven_method_compact.json',compact)
    print(json.dumps(compact,indent=2))


if __name__=='__main__':main()
