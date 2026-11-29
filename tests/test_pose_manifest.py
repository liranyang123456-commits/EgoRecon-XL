"""Metric, endpoint and failure-denominator checks; no model inference."""
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from evaluate_pose_manifest import score_pose,load_sequence,summarize,validate_manifest


class PoseContractTests(unittest.TestCase):
    def setUp(self):
        self.gt=np.tile(np.eye(4),(9,1,1))
        self.gt[:,:3,:3]=Rotation.from_euler('xyz',np.column_stack([
            np.linspace(0,.01,9),np.linspace(0,-.04,9),np.linspace(0,.02,9)])).as_matrix()
        self.gt[:,0,3]=np.linspace(0,4,9)
        self.gt[:,1,3]=np.sin(np.linspace(0,1,9))
        self.rel=np.linalg.inv(self.gt[1:])@self.gt[:-1]

    def test_perfect_and_scaled_translation(self):
        row,_=score_pose(self.gt,self.rel)
        self.assertLess(row['rpe_r'],1e-10)
        self.assertLess(row['ate_sim3_mm'],1e-9)
        self.assertAlmostEqual(row['rotation_ratio'],1.)
        scaled=self.rel.copy();scaled[:,:3,3]*=2.
        row,_=score_pose(self.gt,scaled)
        self.assertGreater(row['translation_error_mm'],0)
        self.assertLess(row['ate_sim3_mm'],1e-9)
        self.assertAlmostEqual(row['path_ratio'],2.)

    def test_identity_and_pure_roll_are_not_ate_replicates(self):
        row,_=score_pose(self.gt,np.tile(np.eye(4),(8,1,1)))
        self.assertIsNone(row['ate_sim3_mm'])
        self.assertEqual(row['ate_undefined_reason'],'zero_predicted_translation_variance')
        pure=self.gt.copy();pure[:,:3,3]=0
        row,_=score_pose(pure,np.linalg.inv(pure[1:])@pure[:-1])
        self.assertIsNone(row['ate_sim3_mm']);self.assertIsNone(row['path_ratio'])
        self.assertAlmostEqual(row['rotation_ratio'],1.)

    def test_nonfinite_and_frame_mismatch_rejected(self):
        broken=self.rel.copy();broken[0,0,0]=np.nan
        with self.assertRaises(ValueError):score_pose(self.gt,broken)
        with self.assertRaises(ValueError):score_pose(self.gt,self.rel[:-1])

    def test_failed_manifest_not_silently_reduced(self):
        with self.assertRaises(ValueError):validate_manifest({'sequences':{'ok':{}},'failed_sequence_count':1})
        with self.assertRaises(ValueError):validate_manifest({'sequences':{'ok':{}},'declared_sequence_count':2})
        self.assertEqual(len(validate_manifest({'sequences':{'ok':{}},'declared_sequence_count':1})),1)

    def test_endpoint_reads_target_rgb_and_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'000000.npz'
            a=np.zeros((2,3,3),np.uint8);a[...,2]=10
            b=np.zeros((2,3,3),np.uint8);b[...,0]=90
            np.savez(p,image_k=a,image_next=b,T_k=self.gt[0],T_next=self.gt[1],intrinsic=np.eye(3))
            rec={'source_files':[str(p),str(p)],'frame_ids':[0,16],
                 'timestamps_seconds':[0,16/30],
                 'frame_source_fields':[{'image':'image_k','pose':'T_k'},{'image':'image_next','pose':'T_next'}]}
            rgb,gt,K,verified=load_sequence(rec)
            np.testing.assert_array_equal(rgb[0],a[...,::-1]);np.testing.assert_array_equal(rgb[1],b[...,::-1])
            np.testing.assert_array_equal(gt,self.gt[:2])
            bad=dict(rec,gt_camera_trace_sha256='bad')
            with self.assertRaisesRegex(ValueError,'GT camera trace'):load_sequence(bad)
            bad=dict(rec,intrinsic=(np.eye(3)*2).tolist())
            with self.assertRaisesRegex(ValueError,'intrinsic matrix'):load_sequence(bad)
            rec['rgb_sha256']=['bad','bad']
            with self.assertRaisesRegex(ValueError,'hash'):load_sequence(rec)

    def test_failures_and_undefined_scores_have_separate_denominators(self):
        records={str(i):{'condition':'camera_only','mesh_id':'test','camera_program_id':str(i)} for i in range(3)}
        rows={'0':{'status':'complete','rpe_r':.1,'ate_sim3_mm':None},
              '1':{'status':'complete','rpe_r':.2,'ate_sim3_mm':.5},'2':{'status':'failed'}}
        result=summarize(rows,records)['all']
        self.assertEqual(result['n_expected'],3);self.assertEqual(result['n_success'],2)
        self.assertEqual(result['metrics']['rpe_r']['n_valid'],2)
        self.assertEqual(result['metrics']['ate_sim3_mm']['n_valid'],1)


def replay_archive(archive,output):
    folder=Path(archive).resolve()/'workspace/experiments/rotation_fix_20261120/evaluation'
    results={}
    for tag in ['full100k_matched9','control9','repaired9']:
        manifest=json.loads((folder/('manifest_'+tag+'.json')).read_text())
        expected=json.loads((folder/(tag+'.json')).read_text())
        differences={key:[] for key in ['rpe_r','rotation_ratio','translation_error_mm','path_ratio','ate_sim3_mm']}
        for name,record in expected.items():
            c2w=np.load(folder/(tag+'__'+name+'.npy'))
            relative=np.linalg.inv(c2w[1:])@c2w[:-1]
            actual,_=score_pose(np.asarray(manifest[name]['gt_c2w']),relative)
            for key in differences:
                if record[key] is None:
                    assert actual[key] is None,(tag,name,key)
                else:
                    differences[key].append(abs(actual[key]-record[key]))
        maxima={key:max(v) for key,v in differences.items()}
        tolerances={key:(1e-6 if key in ['ate_sim3_mm','path_ratio'] else 1e-7) for key in maxima}
        assert all(maxima[key]<tolerances[key] for key in maxima),(tag,maxima)
        results[tag]={'sequences':len(expected),'maximum_absolute_difference':maxima,
                      'tolerances':tolerances,
                      'roundtrip_note':'Reconstruct relative poses from retained C2W, then project SO(3) and chain; ATE/path allow sub-micrometre rounding differences.'}
    report={'kind':'CPU replay of retained sparse-pose outputs; not new native inference',
            'models':results,'new_gpu_inference':False}
    Path(output).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':unittest.main()
