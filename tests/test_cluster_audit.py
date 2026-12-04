"""Tiny offline cluster regressions: geometry, numeric scores and saved state."""
import importlib
from pathlib import Path
import tempfile
import unittest
import warnings
import numpy as np


class ClusterAuditContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():cls.module=importlib.import_module('cluster.cluster_embeddings')
    def test_cosine_scores_are_normalized_and_invariant_to_vector_scale(self):
        ids=[3,7];centroids=np.array([[1.,0.],[0.,1.]])
        labels,scores=self.module.predict_centroid(np.array([[3.,4.],[30.,40.]]),centroids,ids)
        np.testing.assert_array_equal(labels,[7,7]);np.testing.assert_allclose(scores,[.8,.8])
    def test_new_image_path_uses_the_same_post_reduction_cosine(self):
        with warnings.catch_warnings():module=importlib.import_module('cluster.test_new_image')
        class Reducer:
            def transform(self,values):return values*np.array([30.,2.])
        label,score=module.predict_cluster(np.array([1.,1.]),np.array([[1.,0.],[0.,1.]]),Reducer(),[3,7],min_sim=.9)
        self.assertEqual(label,3);self.assertAlmostEqual(score,30/np.sqrt(30**2+2**2))
        label,score=module.predict_cluster(np.zeros(2),np.array([[1.,0.]]),None,[3])
        self.assertEqual(label,-1);self.assertEqual(score,0.)
    def test_non_finite_dimensions_and_centroid_ids_are_rejected(self):
        for vectors,centroids,ids in (([[np.nan,0]],[[1,0]],[0]),([[1,0]],[[np.inf,0]],[0]),([[1,0]],[[1,0]],[])):
            with self.assertRaises(ValueError):self.module.predict_centroid(np.array(vectors),np.array(centroids),ids)
    def test_saving_without_reducer_cannot_reload_stale_previous_reducer(self):
        from sklearn.decomposition import PCA
        with tempfile.TemporaryDirectory() as directory:
            reducer=PCA(n_components=1).fit(np.array([[0.,1.],[1.,0.],[2.,1.]]))
            arguments=(np.array([[1.,0.]]),[0])
            self.module.save_state(directory,*arguments,reducer,'pca',{},['item'],[0],[None])
            self.module.save_state(directory,*arguments,None,'none',{},['item'],[0],[None])
            self.assertFalse((Path(directory)/'reducer.joblib').exists())
            _,loaded,_=self.module.load_state(directory);self.assertIsNone(loaded)
    def test_small_pca_inputs_remain_valid_and_bad_embeddings_are_diagnosed(self):
        reducer,kind=self.module.build_reducer('pca',20,np.array([[0.],[1.]]))
        self.assertEqual(kind,'pca');self.assertEqual(reducer.n_components_,1)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bad_embeding.txt';path.write_text('nan 1')
            self.assertIsNone(self.module.load_embedding(str(path)))
