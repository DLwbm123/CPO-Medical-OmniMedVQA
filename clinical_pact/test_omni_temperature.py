import math
import unittest

import numpy as np

from .omni_temperature import bootstrap_weights, discrimination, fit_temperature, log_top, pad_logits
from .omni_temperature_collect import split_by_image


class TemperatureTransferTests(unittest.TestCase):
    def test_image_groups_are_shared_in_split_and_bootstrap(self):
        images=['x','y','x','a','b','y']
        mask=split_by_image(images,100)
        self.assertEqual(mask,split_by_image(images,100))
        self.assertEqual(mask[0],mask[2])
        self.assertEqual(mask[1],mask[5])
        self.assertEqual(len({i for i,m in zip(images,mask,strict=True) if m}),2)
        d=bootstrap_weights(images,{'bootstrap_seed':100,'bootstrap_samples':25})
        self.assertTrue(np.array_equal(d[:,0],d[:,2]))
        self.assertTrue(np.array_equal(d[:,1],d[:,5]))

    def test_exact_binary_nll_optimum_and_legal_support(self):
        v=pad_logits([[1.,0.]]*4)
        fit=fit_temperature(v,np.asarray([0,0,0,1]),(.01,100.))
        self.assertAlmostEqual(fit['temperature'],1/math.log(3),places=5)
        np.testing.assert_allclose(np.exp(log_top(v,fit['temperature'])),.75,rtol=1e-7)
        self.assertLess(fit['nll_fit'],fit['nll_raw'])

    def test_multiclass_temperature_can_reorder_confidence(self):
        v=pad_logits([[3.,0.,0.,0.],[2.,0.,-20.,-20.]])
        self.assertLess(log_top(v,1.)[0],log_top(v,1.)[1])
        self.assertGreater(log_top(v,.2)[0],log_top(v,.2)[1])
        np.testing.assert_array_equal(v.argmax(axis=1),(v/.2).argmax(axis=1))

    def test_weighted_auroc_and_selective_accuracy(self):
        scores=np.asarray([.9,.8,.8,.4])
        correct=np.asarray([1,0,1,0],dtype=bool)
        weights=np.asarray([[1,1,1,1],[0,2,2,0],[0,0,2,0]])
        result=discrimination(scores,correct,weights)
        np.testing.assert_allclose(result['auroc'],[.875,.5,np.nan])
        np.testing.assert_allclose(result['selective_25'],[1.,0.,1.])
        np.testing.assert_allclose(result['selective_50'],[.5,0.,1.])
