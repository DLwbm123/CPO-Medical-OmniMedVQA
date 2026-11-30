from pathlib import Path
import unittest

from .omni_vision_calibration import calibration, class_metrics, paired_visual
from .testtime.tt_data import UnlabeledItem


def item(i, image, options=('Melanoma','Nevus')):
    return UnlabeledItem(str(i),Path(image),'',options,'AB','test')


class DiagnosticTest(unittest.TestCase):
    def test_bin_edges_and_high_confidence_errors(self):
        records=[{'confidence':.5,'correct':True},{'confidence':.9,'correct':False},
                 {'confidence':1.,'correct':True}]
        result=calibration(records,.9)
        self.assertAlmostEqual(result['ece'],(.5+.45*2)/3)
        self.assertEqual(result['bins'][5]['n'],1)
        self.assertEqual(result['bins'][9]['n'],2)
        self.assertEqual(result['high_confidence_wrong'],1)

    def test_semantic_class_ignores_option_position_and_small_support(self):
        pairs=[(item(i,'x'), 'A') for i in range(9)]
        pairs += [(item(9,'x',('Nevus','Melanoma')),'B'),(item(10,'y'),'B')]
        predicted=[{'correct':True,'letter':gold} for _,gold in pairs]
        predicted[0]={'correct':False,'letter':'B'}
        r=class_metrics(pairs,predicted)
        self.assertEqual(r['gold_categories'],2)
        self.assertEqual(r['eligible_supports'],[10])
        self.assertAlmostEqual(r['macro_recall'],.9)
        self.assertEqual(r['gold_most_common_count'],10)
        self.assertEqual(r['prediction_most_common_count'],9)

    def test_visual_pair_condition_groups_shared_images(self):
        rows=lambda a:[{'correct':bool(i)} for i in a]
        base={'black':rows([0,0,0,1]),'real':rows([0,1,1,0])}
        adapted={'black':rows([0,0,1,0]),'real':rows([1,1,0,1])}
        members=[(item(i,k),'A') for i,k in enumerate(['x','x','y','z'])]
        r=paired_visual(base,adapted,members,{'bootstrap_seed':100,'bootstrap_samples':1000})
        self.assertEqual((r['n'],r['n_images']),(2,1))
        self.assertEqual(r['paired']['ci95'],[.5,.5])
        self.assertEqual(r['checkpoint_only_correct'],1)
