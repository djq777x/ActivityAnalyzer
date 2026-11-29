"""合成特征测试，不代表真实监控实验数据。"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.activity_map import finalize_windows
from src.segment_selector import select_strategies,merge_intervals
from src.review_manager import review_candidates,save_reviews


def fixture():
    n=21
    return pd.DataFrame(dict(window_id=np.arange(n),start=np.arange(n)*5.,end=np.minimum((np.arange(n)+1)*5.,102.3),duration=[5.]*20+[2.3],valid=[True]*n,global_score=np.linspace(0,1,n),local_topk=np.linspace(1,0,n),flow_mean=np.linspace(0,20,n),interference_fraction=[0.]*n,grid_scores=['[]']*n))


class SelectionTests(unittest.TestCase):
    def test_constant_static_never_high(self):
        df=fixture(); df['global_score']=0.; df['local_topk']=0.; df['flow_mean']=0.
        result=finalize_windows(df,{})
        self.assertFalse(result.global_high.any()); self.assertFalse(result.local_high.any())
        self.assertTrue((result.state=='low_activity').all())
        reviews=review_candidates(result,select_strategies(result,{})[0],{},dict(path='D01_static.mp4',duration=102.3))
        self.assertFalse(reviews.category.isin(['A','B','C']).any())

    def test_independent_scale_and_sparse_event(self):
        first=fixture(); other=first.copy(); other['local_topk']*=1000
        a=finalize_windows(first,{}); b=finalize_windows(other,{})
        np.testing.assert_allclose(a.local_norm,b.local_norm)
        np.testing.assert_array_equal(a.global_low_local_high,b.global_low_local_high)
        sparse=fixture(); sparse['global_score']=0.; sparse['local_topk']=0.; sparse.loc[20,'local_topk']=10
        x=finalize_windows(sparse,{})
        self.assertTrue(x.loc[20,'global_low_local_high'])

    def test_quantile_ties_never_both_low_and_high(self):
        df=fixture(); df['global_score']=.5; df.loc[0,'global_score']=0.; df.loc[20,'global_score']=1.
        out=finalize_windows(df,{})
        self.assertFalse((out.global_low & out.global_high).any())
        self.assertEqual(int(out.global_high.sum()),1)

    def test_invalid_and_interference(self):
        df=fixture(); df.loc[0,'valid']=False; df.loc[1,'interference_fraction']=.5
        out=finalize_windows(df,{'interference_threshold':.2})
        self.assertEqual(len(out),len(df)); self.assertEqual(out.loc[0,'state'],'insufficient_data')
        self.assertEqual(out.loc[1,'state'],'suspected_interference'); self.assertTrue(np.isnan(out.loc[0,'global_norm']))

    def test_hard_budget_with_partial_tail_and_gap(self):
        df=fixture(); df.loc[7,'valid']=False
        out=finalize_windows(df,{})
        candidates,comparison,overlaps=select_strategies(out,{})
        total=97.3
        self.assertTrue(np.all(comparison.selected_duration<=comparison.target_duration+1e-7))
        self.assertTrue(np.allclose(comparison.effective_duration,total))
        self.assertFalse((candidates.window_id==7).any())
        for row in comparison.itertuples():
            chosen=candidates.loc[(candidates.method==row.method)&(candidates.budget==row.budget)]
            self.assertAlmostEqual(chosen.duration.sum(),row.selected_duration)
            self.assertFalse(chosen.window_id.duplicated().any())
        b0=comparison.loc[comparison.method=='B0'].iloc[0]
        self.assertEqual(b0.merged_interval_count,2)
        self.assertTrue(((overlaps.temporal_iou>=0)&(overlaps.temporal_iou<=1)).all())

    def test_tiny_budget_is_empty(self):
        out=finalize_windows(fixture(),{})
        candidates,comparison,_=select_strategies(out,{'budgets':[.001]})
        self.assertEqual(len(candidates.loc[candidates.method!='B0']),0)
        self.assertTrue((comparison.loc[comparison.method!='B0','coverage_ratio']==0).all())

    def test_review_reproducibility_and_no_padding(self):
        out=finalize_windows(fixture(),{})
        cand,_,_=select_strategies(out,{})
        info={'path':'D01_test.mp4','duration':102.3}
        a=review_candidates(out,cand,{'review_count':20,'random_review_count':5},info)
        b=review_candidates(out,cand,{'review_count':20,'random_review_count':5},info)
        self.assertEqual(a.candidate_id.tolist(),b.candidate_id.tolist())
        self.assertFalse(a.candidate_id.duplicated().any())
        self.assertFalse(a[['category','window_id']].duplicated().any())
        self.assertEqual((a.category=='RANDOM').sum(),5)
        self.assertLess((a.category=='B').sum(),20)
        self.assertTrue((a.clip_start>=0).all()); self.assertTrue((a.clip_end<=102.3).all())
        self.assertTrue((a.clip_start<=a.start).all()); self.assertTrue((a.clip_end>=a.end).all())

    def test_review_edit_preserves_other_rows(self):
        out=finalize_windows(fixture(),{}); cand,_,_=select_strategies(out,{})
        reviews=review_candidates(out,cand,{},dict(path='D01.mp4',duration=102.3))
        with tempfile.TemporaryDirectory() as d:
            reviews.to_csv(Path(d)/'review_candidates.csv',index=False)
            subset=reviews.iloc[:1].copy(); subset['notes']='人工核查'; subset['minority_motion']='是'
            result=save_reviews(d,subset)
            saved=pd.read_csv(result,keep_default_na=False)
            self.assertEqual(len(saved),len(reviews)); self.assertEqual(saved.iloc[0].notes,'人工核查')
            self.assertEqual(saved.iloc[0].minority_motion,'是')
            self.assertEqual(saved.iloc[1].notes,'')

    def test_empty_input_and_invalid_quantiles(self):
        out=finalize_windows(fixture().iloc[:0],{})
        self.assertEqual(len(select_strategies(out,{})[0]),0)
        with self.assertRaises(ValueError): finalize_windows(fixture(),{'q_low':.9,'q_high':.2})
        with self.assertRaises(ValueError): select_strategies(finalize_windows(fixture(),{}),{'budgets':[1.2]})

    def test_disabled_methods_do_not_classify_or_select(self):
        for methods,column,selected_method in [(['global'],'global_norm','B2'),(['local'],'local_norm','B3'),(['flow'],'flow_norm','B4')]:
            with self.subTest(methods=methods):
                cfg={'methods':methods}
                out=finalize_windows(fixture(),cfg)
                self.assertFalse(out.global_low_local_high.any())
                self.assertTrue((out.state=='low_activity').any())
                self.assertTrue((out.state=='high_activity').any())
                for other in ['global_norm','local_norm','flow_norm']:
                    if other!=column: self.assertTrue(out[other].isna().all())
                self.assertTrue(out.fusion_score.isna().all())
                cand,comp,_=select_strategies(out,cfg)
                self.assertEqual(set(comp.method),{'B0','B1',selected_method})
                reviews=review_candidates(out,cand,cfg,dict(path='D01.mp4',duration=102.3))
                self.assertFalse(reviews.category.isin(['A','B','C','D']).any())

    def test_fusion_enables_its_inputs(self):
        out=finalize_windows(fixture(),{'methods':['fusion']})
        self.assertTrue(out.fusion_score.notna().all())
        self.assertTrue(out.flow_norm.isna().all())
        self.assertTrue(out.global_low_local_high.any())

    def test_random_review_includes_entire_invalid_timeline(self):
        df=fixture(); df['valid']=False
        out=finalize_windows(df,{})
        cand,comp,_=select_strategies(out,{})
        self.assertEqual(comp.selected_duration.sum(),0)
        reviews=review_candidates(out,cand,{'random_review_count':100},dict(path='D01.mp4',duration=102.3))
        self.assertEqual(len(reviews),len(df))
        self.assertTrue((reviews.category=='RANDOM').all())
        self.assertFalse(reviews.valid.any())
        self.assertTrue((reviews.state=='insufficient_data').all())
        self.assertEqual(set(reviews.window_id),set(df.window_id))

    def test_zero_review_counts_saved_without_error(self):
        out=finalize_windows(fixture(),{})
        cand,_,_=select_strategies(out,{})
        reviews=review_candidates(out,cand,{'review_count':0,'random_review_count':0},dict(path='D01.mp4',duration=102.3))
        self.assertTrue(reviews.empty)
        with tempfile.TemporaryDirectory() as d:
            result=save_reviews(d,reviews)
            self.assertTrue(pd.read_csv(result).empty)

    def test_merge_never_bridges_missing_interval(self):
        self.assertEqual(merge_intervals([[0,5],[5,10],[15,20]]),[[0.,10.],[15.,20.]])


if __name__=='__main__': unittest.main()
