"""Masking, differentiable PAPO objectives and frozen three-arm selection."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from trl.trainer.utils import selective_log_softmax

from .papo import PAPOMixin, masked_patches, patch_mask, papo_terms, token_entropy
from .v31_metrics import step1_decision

HERE=Path(__file__).parent
CONTRACT=json.loads((HERE/'v31_overnight_protocol.json').read_text())
STEP1=json.loads((HERE/'v31_step1_protocol.json').read_text())


class PAPOTests(TestCase):
    def test_recomputed_token_logps_preserve_bf16_values_and_gradients(self):
        params=torch.randn(2,3,16,dtype=torch.bfloat16)
        values=[params.clone().requires_grad_() for _ in range(2)]
        ids=torch.tensor([[1,5,8],[3,2,7]])
        direct=selective_log_softmax(values[0],ids)
        recomputed=checkpoint(selective_log_softmax,values[1],ids,use_reentrant=False)
        self.assertTrue(torch.equal(direct,recomputed))
        grads=[torch.autograd.grad(x.sum(),p)[0] for x,p in zip((direct,recomputed),values,strict=True)]
        self.assertTrue(torch.equal(*grads))

    def test_deterministic_patch_grid_has_expected_rate_and_shared_group_mask(self):
        cfg=CONTRACT['papo']
        processor=SimpleNamespace(patch_size=14,temporal_patch_size=2,
                                  image_mean=[.4,.5,.6],image_std=[.2,.2,.3])
        pixels=torch.ones(2*16,3*2*14**2)
        grids=torch.tensor([[1,4,4],[1,4,4]])
        result=masked_patches(pixels,grids,processor,cfg,100,7,'q')
        flags=patch_mask(16,.6,100,7,'q')
        self.assertTrue(torch.equal(result[:16],result[16:]))
        self.assertTrue(torch.equal(result[~flags.repeat(2)],pixels[~flags.repeat(2)]))
        black=torch.tensor([-2.,-2.5,-2.]).repeat_interleave(2*14**2)
        torch.testing.assert_close(result[:16][flags],black.expand(sum(flags),-1))
        self.assertTrue(torch.equal(flags,patch_mask(16,.6,100,7,'q')))
        sampled=torch.cat([patch_mask(500,.6,100,i,'q') for i in range(20)])
        self.assertAlmostEqual(float(sampled.float().mean()),.6,delta=.02)

    def test_padded_logits_have_zero_effect_and_both_branches_receive_gradient(self):
        policy=torch.tensor([[-1.,-2.,100.],[-2.,50.,-100.]],requires_grad=True)
        replacement=torch.tensor([[-2.,-3.,-100.],[-2.2,-50.,100.]],requires_grad=True)
        real_logits=torch.randn(2,3,5,requires_grad=True)
        masked_logits=torch.randn(2,3,5,requires_grad=True)
        valid=torch.tensor([[1,1,0],[1,0,0]])
        kl,a,b=papo_terms(policy,replacement,token_entropy(real_logits),token_entropy(masked_logits),valid)
        expected=(torch.expm1(torch.tensor(1.))-1+torch.expm1(torch.tensor(.2))-.2)/2
        torch.testing.assert_close(kl,expected)
        same,_,_=papo_terms(policy,policy,token_entropy(real_logits),token_entropy(real_logits),valid)
        self.assertEqual(float(same.detach()),0.)
        (-.01*kl+.03*a+.03*b).backward()
        for grad in (policy.grad,replacement.grad,real_logits.grad,masked_logits.grad):
            self.assertTrue(torch.equal(grad[~valid.bool()],torch.zeros_like(grad[~valid.bool()])))
            self.assertGreater(float(grad[valid.bool()].abs().sum()),0.)

    def test_zero_coefficients_keep_three_bitwise_identical_updates(self):
        class Baseline:
            def compute_loss(self,model,inputs,*args):
                _,advantage=inputs
                return -(model*advantage).sum()
        class WithPAPO(PAPOMixin,Baseline):
            pass
        reference=Baseline()
        quiet=object.__new__(WithPAPO)
        quiet.papo_enabled=False
        first=torch.arange(8,dtype=torch.float32).requires_grad_()
        second=first.detach().clone().requires_grad_()
        with patch('clinical_pact.papo.masked_patches') as published:
            for k in range(3):
                rewards=[(p.detach().sin()>k*.1).float() for p in (first,second)]
                self.assertTrue(torch.equal(*rewards))
                adv=[(x-x.mean())/(x.std()+.0001) for x in rewards]
                self.assertTrue(torch.equal(*adv))
                for trainer,p,r,a in zip((reference,quiet),(first,second),rewards,adv,strict=True):
                    trainer.compute_loss(p,(r,a)).backward()
                self.assertTrue(torch.equal(first.grad,second.grad))
                with torch.no_grad():
                    first.add_(first.grad,alpha=-.01)
                    second.add_(second.grad,alpha=-.01)
                self.assertTrue(torch.equal(first,second))
                first.grad=second.grad=None
            published.assert_not_called()

    def test_three_arm_rule_and_eligibility(self):
        arm=lambda acc,dep,passed=True:{'passed':passed,'balanced_accuracy':acc,'image_dependence':dep}
        def route(a,p,kl=arm(.60,.08)):
            return step1_decision({'kl':kl,'anchor':a,'papo':p},STEP1,CONTRACT)
        self.assertEqual(route(arm(.61,.09),arm(.61,.09)),'kl')
        self.assertEqual(route(arm(.64,.12),arm(.66,.15)),'papo')
        self.assertEqual(route(arm(.64,.13),arm(.65,.11)),'anchor')
        self.assertEqual(route(arm(.64,.12),arm(.65,.13)),'anchor')
        self.assertEqual(route(arm(.56,.05,False),arm(.58,.10),arm(.57,.04,False)),'papo')
        self.assertEqual(route(arm(.56,.05,False),arm(.57,.06,False),arm(.57,.04,False)),'stop')
