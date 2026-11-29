"""Small deterministic checks of the v3.1 loss, cohorts and routing."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from .blind_anchor import (BlindAnchorMixin, binary_item, blind_kl, cache_reference, stream_rows,
                          update_weight, use_on_demand_zero_fetch)
from .v3_memory import balance_binary_records, split_records
from .v3_train import V3Trainer
from .v31_metrics import apply_image_dependence, first_seed_gate, main_gate, step1_decision
from .v31_step0 import binary_metrics, mean_kl, select_reference

HERE = Path(__file__).parent
MAIN = json.loads((HERE/'v31_main_protocol.json').read_text())


class V31Tests(TestCase):
    def test_binary_memory_is_balanced_or_omitted(self):
        records=[[i,1.] for i in range(60)]
        empty,status=balance_binary_records(records,[0]*60,20,100)
        self.assertFalse(empty)
        self.assertTrue(status['degenerate_memory'])
        labels=[0]*39+[1]*21
        balanced,status=balance_binary_records(records,labels,20,100)
        self.assertEqual(status['selected_by_label'],{'yes':21,'no':21})
        self.assertEqual(sum(labels[i] for i,_ in balanced),21)
        self.assertEqual(balanced,balance_binary_records(records,labels,20,100)[0])
        self.assertEqual(records,[[i,1.] for i in range(60)])

    def test_omitted_task_creates_no_replay_losses(self):
        dummy=SimpleNamespace(stage=3,kinds=('medbook','pathvqa'),
             spec={**MAIN,'seed':100},_audit=Mock(),_scores=Mock(),partitions={'pathvqa':([],[])})
        V3Trainer._prepare_step(dummy,None,1)
        self.assertEqual(dummy.bound_step,(1,'pathvqa',[]))
        dummy._scores.assert_not_called()

    def test_image_dependence_gate_preserves_kl_decision(self):
        amendment={'applies_to':['anchor','papo'],'minimum_image_dependence':.0487}
        report={'checks':{'four_original_checks':True},'image_dependence':.0486,'passed':True}
        self.assertIs(apply_image_dependence('kl',report,amendment),report)
        self.assertFalse(apply_image_dependence('papo',report,amendment)['passed'])
        self.assertTrue(apply_image_dependence('anchor',{**report,'image_dependence':.0487},amendment)['passed'])

    def test_trace_is_invalidated_before_each_zero_root_reset(self):
        class Coordinator:
            def __init__(self):
                self.mode='invalid'
                self.invalidations=0
            def is_invalid_trace(self):
                return self.mode=='invalid'
            def _invalidate_trace(self):
                self.invalidations+=1
                self.mode='invalid'
            def reset_step(self):
                self.mode='record' if self.mode=='invalid' else 'complete'
        c=Coordinator()
        engine=SimpleNamespace(optimizer=SimpleNamespace(parameter_offload=
            SimpleNamespace(get_param_coordinator=lambda:c)))
        use_on_demand_zero_fetch(engine)
        use_on_demand_zero_fetch(engine)
        for _ in range(5):
            c.reset_step()
            self.assertEqual(c.mode,'record')
        self.assertEqual(c.invalidations,4)

    def test_gradient_flows_only_into_binary_policy(self):
        logits = torch.tensor([.7,-.4],requires_grad=True)
        ref = torch.tensor([.4,.6]).log().requires_grad_()
        policy = logits.log_softmax(0)
        kl = blind_kl(policy,ref)
        torch.testing.assert_close(kl,(policy.exp()*(policy-ref)).sum())
        kl.backward()
        self.assertGreater(float(logits.grad.norm()),0.)
        self.assertIsNone(ref.grad)
        self.assertEqual(float(blind_kl(policy,policy).detach()),0.)
        with self.assertRaises(ValueError):
            blind_kl(torch.ones(3),ref)

    def test_reproducible_reference_and_closed_only(self):
        closed = {'id':'first','answer':'Yes'}
        opened = {'id':'second','answer':'liver'}
        self.assertTrue(binary_item(closed))
        self.assertFalse(binary_item(opened))
        selected = stream_rows([closed,opened],[1,1,0,0],2,2)
        self.assertEqual(selected,[opened,closed])
        with self.assertRaises(ValueError):
            stream_rows([closed,opened],[1,0],1,2)
        model = torch.nn.Linear(1,2)
        with patch('clinical_pact.blind_anchor.fp32_scores',return_value=torch.tensor([1.,2.])) as score:
            ref = cache_reference(model,None,[r for r in selected if binary_item(r)],None,'cpu')
            self.assertTrue(model.training)
            self.assertEqual(set(ref),{'first'})
            self.assertEqual(float(blind_kl(torch.tensor([1.,2.]).log_softmax(0),torch.tensor(ref['first']))),0.)
            self.assertTrue(score.call_args.kwargs['black_image'])

    def test_dual_updates_and_bounds(self):
        cfg=MAIN['blind_anchor']
        self.assertEqual([update_weight(w,d,cfg) for w,d in
                          [(1.,.03),(1.,.009),(1.,.02),(.1,.001),(90.,.021)]],
                         [2.,.5,1.,.1,100.])

    def test_question_split_and_training_only_replay(self):
        original = [[i,1.] for i in range(24)]
        replay,held = split_records(original,4,1/3,100)
        self.assertEqual((replay,held),split_records(original,4,1/3,100))
        a,b = ({i//4 for i,_ in side} for side in (replay,held))
        probe = {6,7,8}
        self.assertEqual((len(a),len(b)),(4,2))
        self.assertFalse(a&b or a&probe or b&probe)
        dummy = SimpleNamespace(stage=2,kinds=('medbook',),spec={**MAIN,'seed':100},
            partitions={'medbook':(replay,held)},accelerator=SimpleNamespace(process_index=0,num_processes=1),
            _audit=Mock(),_scores=Mock(return_value=(torch.tensor([1.,0.]),0)))
        V3Trainer._prepare_step(dummy,None,1)
        for fn in dummy.bound_step[2]:
            fn()
        self.assertTrue(all(args[0][2]//4 in a for args in dummy._scores.call_args_list))

    def test_audit_only_controls_weight(self):
        replay,held = split_records([[i,1.] for i in range(24)],4,1/3,100)
        model = torch.nn.Linear(1,2)
        make = lambda replay_control: SimpleNamespace(spec={**MAIN,'control_from_replay':replay_control},
            new_kind='medbook',partitions={'medbook':(replay,held)},weights={'medbook':0.},
            _audit_records=Mock(side_effect=[0,len(held)]),fisher=None,audit_history=[],
            accelerator=SimpleNamespace(is_main_process=False))
        current, ablation = make(False), make(True)
        V3Trainer._audit(current,model,10)
        V3Trainer._audit(ablation,model,10)
        self.assertAlmostEqual(current.weights['medbook'],.49)
        self.assertEqual(ablation.weights['medbook'],0.)

    def test_disabled_path_three_update_exactness(self):
        import random

        records = [[i,1.] for i in range(24)]
        passed,_ = split_records(records,4,0.,100)
        self.assertIs(passed,records)
        for replay_enabled in (False,True):
            params = [torch.tensor([.25,.5],requires_grad=True) for _ in range(2)]
            for step in range(3):
                gen = torch.Generator().manual_seed(100+step)
                rewards = [torch.rand(8,generator=torch.Generator().manual_seed(gen.initial_seed()))>.4
                           for _ in params]
                self.assertTrue(torch.equal(*rewards))
                adv = [(r.float()-r.float().mean())/(r.float().std()+.0001) for r in rewards]
                self.assertTrue(torch.equal(*adv))
                grads = []
                for index,p in enumerate(params):
                    objective = ((p[0]+torch.arange(8)*p[1]).log_softmax(0)*adv[index]).mean()
                    if replay_enabled:
                        selected = random.Random(step).sample((records,passed)[index],8)
                        objective += torch.stack([torch.nn.functional.softplus(1-p[i%2]) for i,_ in selected]).mean()
                    grads.append(torch.autograd.grad(objective,p)[0])
                self.assertTrue(torch.equal(*grads))
                with torch.no_grad():
                    for p,g in zip(params,grads,strict=True):
                        p.add_(g,alpha=-.01)
                self.assertTrue(torch.equal(*params))

    def test_anchor_enters_current_loss_with_exact_closed_denominator(self):
        class Base:
            def compute_loss(self,*args):
                return torch.tensor(3.)
        class Driver(BlindAnchorMixin,Base):
            pass
        t = object.__new__(Driver)
        t.anchor_closed = {'closed':{'id':'closed','answer':'no'}}
        t.anchor_reference = {'closed':torch.tensor([.6,.4]).log()}
        t.anchor_closed_per_update = 2
        t.anchor_weight = 3.
        t.anchor_batch_kl = []
        t.pact_processor = t.anchor_tokens = None
        t.accelerator = SimpleNamespace(device='cpu')
        logits=torch.tensor([.3,.5],requires_grad=True)
        policy=logits.log_softmax(0)
        with patch('clinical_pact.blind_anchor.log_scores',return_value=policy) as call:
            t.anchor_id='open'
            self.assertEqual(float(t.compute_loss(None,None)),3.)
            call.assert_not_called()
            t.anchor_id='closed'
            actual=t.compute_loss(None,None)
            expected=3.+1.5*blind_kl(policy,t.anchor_reference['closed'])
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_frozen_routes(self):
        cfg0=json.loads((HERE/'v31_step0_protocol.json').read_text())
        data={k:{'black':{'yes_fraction':.5,'mean_p_yes':.5,'kl_to_medbook_start':0.}}
              for k in cfg0['checkpoints']}
        self.assertFalse(select_reference(data,cfg0)['run_anchor'])
        data['gspo_pathvqa']['black']['yes_fraction']=.9
        self.assertEqual(select_reference(data,cfg0)['reference'],'stage_start')
        data['medbook_start']['black']['mean_p_yes']=.9
        self.assertEqual(select_reference(data,cfg0)['reference'],'base')
        data['base']['black']['mean_p_yes']=.9
        self.assertFalse(select_reference(data,cfg0)['run_anchor'])
        a=np.log([[.6,.4],[.3,.7]])
        self.assertEqual(binary_metrics(a,np.array([0,1]))['balanced_accuracy'],1.)
        self.assertEqual(mean_kl(a,a),0.)
        cfg1=json.loads((HERE/'v31_step1_protocol.json').read_text())
        arms={'kl':{'passed':True,'balanced_accuracy':.60,'image_dependence':.05},
              'anchor':{'passed':True,'balanced_accuracy':.61,'image_dependence':.07}}
        self.assertEqual(step1_decision(arms,cfg1),'anchor')
        self.assertEqual(step1_decision({'kl':arms['kl']},cfg1),'kl')
        self.assertEqual(step1_decision({'kl':{'passed':False}},cfg1),'stop')

    def test_pooled_gate_uses_common_counts_and_foreseen_fallback(self):
        retention={k:{'n':100,'control_flips':30,'method_flips':10,
                      'method_only_retains':21,'control_only_retains':1} for k in ('medbook','pathvqa')}
        make=lambda a,d,f:{'acquisition':{'pathvqa':a,'slake':a},
                           'image_dependence':{'pathvqa':d,'slake':d},'final_macro':f}
        row={'retention':retention,'control':make(.65,.1,.60),'method':make(.65,.1,.63)}
        self.assertTrue(first_seed_gate(row,MAIN)['passed'])
        self.assertTrue(main_gate({i:row for i in (100,101,102)},MAIN,True)['passed'])
        row['method']['acquisition']['pathvqa']=.60
        self.assertFalse(first_seed_gate(row,MAIN)['passed'])
