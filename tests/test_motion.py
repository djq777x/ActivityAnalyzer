"""合成像素级测试，不作为真实监控实验结果。"""
import unittest
import cv2
import numpy as np
from src.global_activity import preprocess, make_roi, compute_global
from src.local_activity import compute_local
from src.optical_flow import compute_flow
from src.activity_fusion import normalize_scores, fuse_scores


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(width=128, height=128, gaussian_kernel=0, detect_camera_shake=False,
                        grid_rows=8, grid_cols=8, topk=3)
        self.blank = np.zeros((128,128), np.uint8)
        self.mask = make_roi(self.blank.shape, self.cfg)

    def test_stationary_is_zero(self):
        f, d, m = compute_global(self.blank, self.blank, self.mask, self.cfg)
        loc = compute_local(d,m,self.mask,self.cfg)
        flow = compute_flow(self.blank,self.blank,self.mask,self.cfg)
        self.assertEqual(f['global_ratio'],0)
        self.assertEqual(loc['local_topk'],0)
        self.assertEqual(flow['flow_mean'],0)
        self.assertEqual(flow['flow_direction_histogram'],[0.0]*8)

    def test_small_local_motion_not_diluted(self):
        frame = self.blank.copy()
        frame[32:48,32:48]=255
        f,d,m = compute_global(self.blank,frame,self.mask,self.cfg)
        loc = compute_local(d,m,self.mask,self.cfg)
        self.assertAlmostEqual(f['global_ratio'],1/64)
        self.assertAlmostEqual(f['global_intensity'],255/64)
        self.assertEqual(loc['local_max'],1)
        self.assertAlmostEqual(loc['local_topk'],1/3)
        self.assertEqual(loc['significant_regions'][0]['row'],2)
        self.assertEqual(loc['significant_regions'][0]['col'],2)

    def test_roi_excludes_outside_motion_and_denominator(self):
        roi_cfg = dict(self.cfg, roi=[[0,0],[.49,0],[.49,1],[0,1]])
        mask=make_roi(self.blank.shape,roi_cfg)
        frame=self.blank.copy(); frame[:,80:]=255
        f,d,m=compute_global(self.blank,frame,mask,roi_cfg)
        self.assertEqual(f['global_ratio'],0)
        self.assertEqual(compute_local(d,m,mask,roi_cfg)['local_max'],0)
        frame=self.blank.copy(); frame[32:48,32:48]=255
        f,d,m=compute_global(self.blank,frame,mask,roi_cfg)
        self.assertAlmostEqual(f['global_ratio'],256/mask.sum())

    def test_brightness_jump_flag_and_compensation(self):
        prev=np.full((128,128),30,np.uint8)
        frame=np.full((128,128),90,np.uint8)
        f,_,_=compute_global(prev,frame,self.mask,self.cfg)
        self.assertTrue(f['illumination_change'])
        self.assertEqual(f['brightness_offset'],60)
        self.assertEqual(f['global_raw_ratio'],1)
        self.assertEqual(f['global_ratio'],0)

    def test_aspect_ratio_and_validation(self):
        result=preprocess(np.zeros((100,200,3),np.uint8),dict(width=100,height=100))
        self.assertEqual(result.shape,(50,100))
        with self.assertRaises(ValueError):
            preprocess(np.zeros((30,30),np.uint8),dict(gaussian_kernel=4))
        with self.assertRaises(ValueError):
            make_roi((128,128),dict(roi=[[0,0],[1.1,0],[0,1]]))

    def test_optical_flow_translation(self):
        rng=np.random.default_rng(42)
        prev=rng.integers(0,256,(128,128),dtype=np.uint8)
        prev=cv2.GaussianBlur(prev,(3,3),0)
        shifted=cv2.warpAffine(prev,np.float32([[1,0,2],[0,1,0]]),(128,128))
        mask=np.zeros_like(prev,dtype=bool); mask[20:-20,20:-20]=True
        flow=compute_flow(prev,shifted,mask,self.cfg)
        self.assertGreater(flow['flow_mean'],1.7)
        self.assertLess(flow['flow_mean'],2.3)
        self.assertAlmostEqual(sum(flow['flow_direction_histogram']),1,places=5)
        self.assertGreater(flow['flow_direction_histogram'][0]+flow['flow_direction_histogram'][-1],.9)

    def test_shift_flag_preserves_motion(self):
        rng=np.random.default_rng(11)
        prev=rng.integers(0,256,(128,128),dtype=np.uint8)
        frame=cv2.warpAffine(prev,np.float32([[1,0,3],[0,1,0]]),(128,128))
        f,_,_=compute_global(prev,frame,self.mask,dict(self.cfg,detect_camera_shake=True))
        self.assertTrue(f['shake_suspected'])
        self.assertGreater(f['global_ratio'],.5)

    def test_normalization_and_fusion(self):
        values,limits=normalize_scores([0,1,2,np.nan],0,1)
        np.testing.assert_allclose(values[:3],[0,.5,1])
        self.assertTrue(np.isnan(values[3]))
        self.assertEqual(limits,dict(lower=0,upper=2))
        zeros,_=normalize_scores([0,0,0])
        np.testing.assert_equal(zeros,[0,0,0])
        sparse,_=normalize_scores([0]*99+[1])
        self.assertEqual(sparse[-1],1)
        self.assertEqual(float(sparse[:-1].sum()),0)
        self.assertAlmostEqual(float(fuse_scores(.1,.9,{})),.58)
        with self.assertRaises(ValueError):
            fuse_scores(0,1,dict(fusion_global_weight=-1))

if __name__ == '__main__':
    unittest.main()
