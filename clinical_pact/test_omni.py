from pathlib import Path
import json
from unittest import TestCase

from .answer_decisions import choice_view
from .omni_data import gold_letter
from .omni_study import acquisition, study_decisions
from .omni_trial import choose_memory_partition, gold_reward, question_groups

CFG=json.loads(Path(__file__).with_name('omni_feasibility_protocol.json').read_text())


class OmniTests(TestCase):
    def test_gold_parsing_and_exact_reward(self):
        question='Choose one.\nA. red\nB. blue\nC. green'
        self.assertEqual(gold_letter(question,'Blue'),'B')
        self.assertIsNone(gold_letter(question,'no match'))
        self.assertEqual(gold_reward([[{'content':r'Reason. \boxed{B}'}],'C','D'],
                                      ['B','B','B'],['ABC']*3),[1.,0.,0.])

    def test_variable_rotations_match_existing_four_choice_semantics(self):
        question='Choose one.\nA. f\nB. g\nC. h\nD. i'
        row={'id':'q','image':'/test.png','question':question,'options':['f','g','h','i'],
             'letters':'ABCD','source_dataset':'synthetic','gold':'B'}
        group=question_groups([row])[0]
        for offset,(v,gold) in enumerate(group):
            old,k=choice_view(dict(question=question,answer='B'),offset)
            self.assertEqual((v.question,gold),(old['question'],k))
        short={**row,'id':'s','letters':'AB','options':['f','g'],'question':'Choose one.\nA. f\nB. g'}
        membership=question_groups([row,short])
        r,a=choose_memory_partition(membership,1/3,100)
        self.assertFalse({v.id for v,_ in r}&{v.id for v,_ in a})
        self.assertEqual(r+a,choose_memory_partition(membership,1/3,100)[0]+choose_memory_partition(membership,1/3,100)[1])
        self.assertEqual(sorted([len(r),len(a)]),[2,4])

    def test_frozen_qualification_logic(self):
        self.assertTrue(acquisition({'estimate':.05,'ci95':[.001,.2]},CFG))
        self.assertFalse(acquisition({'estimate':.05,'ci95':[0.,.2]},CFG))
        first,second=CFG['first_task'],CFG['second_task']
        row=lambda real,black: {'real':{'accuracy':real},'black':{'accuracy':black}}
        hold=lambda d,ci: {'real':{'estimate':d,'ci95':ci}}
        reference={k:row(.6,.3) for k in CFG['validation_sizes']}
        matrix={'E0':{'tasks':reference},'E1':{'tasks':{**reference,first:row(.67,.49)}},
                'E3':{'tasks':{**reference,first:row(.64,.45)}}}
        e1={k:hold(0.,[-.02,.02]) for k in reference}
        e1[first]=hold(.07,[.01,.12])
        e1[second]=hold(-.06,[-.07,-.05])
        gates=study_decisions(CFG,matrix,{'E1-E0':e1,'E3-E1':{first:hold(-.03,[-.04,.02])}})
        self.assertTrue(gates['acquisition']['E1']['passed'])
        self.assertFalse(gates['cross_modal_interference']['detected'])
        self.assertTrue(gates['forgetting']['detected'])
        self.assertTrue(gates['image_dependency_checks']['E1'][first]['shortcut_flag'])
