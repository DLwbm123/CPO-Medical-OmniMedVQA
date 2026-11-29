"""Stage-local yes/no KL anchor with cached, gradient-free references."""
import itertools
import json
import os
from pathlib import Path

import torch
from transformers import TrainerCallback

from .data import load_split
from .scoring import normalize
from .score_retained_checkpoints import write_json
from .v3_memory import TASKS, candidate_tokens, fp32_scores


def binary_item(row):
    return normalize(row['answer']) in ('yes','no')


def stream_rows(rows, sampler, count, repeats):
    sampled = list(itertools.islice(iter(sampler),count*repeats))
    groups = [sampled[i:i+repeats] for i in range(0,len(sampled),repeats)]
    if len(groups) != count or any(len(g)!=repeats or len(set(g))!=1 for g in groups):
        raise ValueError('blind anchor expects one repeated prompt per microstep')
    selected = [rows[g[0]] for g in groups]
    if len({str(r['id']) for r in selected}) != count:
        raise ValueError('blind anchor stream contains duplicate prompts')
    return selected


def blind_kl(policy, reference):
    if policy.shape != (2,) or reference.shape != (2,):
        raise ValueError('blind KL requires two legal log probabilities')
    reference = reference.detach().to(policy)
    return (policy.exp()*(policy-reference)).sum()


def update_weight(weight, kl, p):
    if kl > p['budget_nats']:
        weight *= p['update_factor']
    elif kl < p['budget_nats']*p['low_budget_fraction']:
        weight /= p['update_factor']
    return min(p['max_weight'],max(p['min_weight'],weight))


def log_scores(model, processor, row, device, tokens, *, black):
    return fp32_scores(model,processor,row,device,tokens,black_image=black).log_softmax(-1)


def cache_reference(model, processor, closed, tokens, device):
    mode = model.training
    model.eval()
    try:
        with torch.no_grad():
            return {str(r['id']):log_scores(model,processor,r,device,tokens,black=True).detach().tolist()
                    for r in closed}
    finally:
        model.train(mode)


def use_on_demand_zero_fetch(engine):
    coordinator = engine.optimizer.parameter_offload.get_param_coordinator()
    if getattr(coordinator,'_v31_on_demand_fetch',False):
        return
    reset = coordinator.reset_step

    def reset_without_reusing_trace():
        # Auxiliary forwards and checkpoint recomputation can follow different
        # module orders. Keep ZeRO's immediate gather and skip trace replay.
        if not coordinator.is_invalid_trace():
            coordinator._invalidate_trace()
        return reset()

    coordinator.reset_step=reset_without_reusing_trace
    coordinator._v31_on_demand_fetch=True


class BlindAnchorMixin:
    def __init__(self,*args,anchor_config,anchor_reference,anchor_dir,**kwargs):
        super().__init__(*args,**kwargs)
        if self.accelerator.num_processes not in (1,2) or self.args.steps_per_generation != 1:
            raise ValueError('the frozen anchor requires one question per microstep')
        self.anchor_cfg = anchor_config
        self.anchor_dir = anchor_dir
        self.anchor_reference_kind = anchor_reference
        self.anchor_tokens = candidate_tokens(self.pact_processor.tokenizer,'pathvqa')
        count = anchor_config['stream_updates']*self.args.gradient_accumulation_steps
        rows = stream_rows(self.train_dataset.rows,self._get_train_sampler(),count,self.num_generations)
        self.anchor_ids = [str(r['id']) for r in rows]
        self.anchor_closed = {str(r['id']):r for r in rows if binary_item(r)}
        self.anchor_audit = list(self.anchor_closed.values())[:anchor_config['audit_questions']]
        if len(self.anchor_audit) != anchor_config['audit_questions']:
            raise ValueError('binary audit stream is shorter than the frozen cohort')
        self.anchor_weight = anchor_config['initial_weight']
        self.anchor_audit_row = None
        self.anchor_batch_kl = []
        self.anchor_id = None
        self.add_callback(AnchorAudit(self))

    def prepare_anchor(self, model):
        path = self.anchor_dir/'private'/'blind_reference.json'
        path.parent.mkdir(exist_ok=True,mode=0o700)
        if self.anchor_reference_kind == 'stage_start':
            ref = cache_reference(model,self.pact_processor,self.anchor_closed.values(),
                                  self.anchor_tokens,self.accelerator.device)
            if self.accelerator.is_main_process:
                write_json(path, {'ids':self.anchor_ids,'reference':'stage_start','log_probs':ref})
        elif self.anchor_reference_kind == 'base':
            payload = json.loads(path.read_text())
            if payload['ids'] != self.anchor_ids or payload['reference'] != 'base':
                raise ValueError('cached base reference does not match the frozen training stream')
            ref = payload['log_probs']
        else:
            raise ValueError('unknown blind reference')
        if set(ref) != set(self.anchor_closed):
            raise ValueError('blind reference must cover the closed current stream exactly')
        self.anchor_reference = {k:torch.tensor(v,device=self.accelerator.device,dtype=torch.float32)
                                 for k,v in ref.items()}

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, n = super().get_batch_samples(epoch_iterator,num_batches,device)
        ids = [str(batch[0]['pact_question_id']) for batch in batches]
        start = self.state.global_step*self.args.gradient_accumulation_steps
        if ids != self.anchor_ids[start:start+len(ids)] or any(
            len({r['pact_question_id'] for r in batch})!=1 for batch in batches
        ):
            raise ValueError('actual training batch does not match the cached current stream')
        self.anchor_closed_per_update = sum(k in self.anchor_closed for k in ids)
        return batches, n

    def _generate_and_score_completions(self,inputs):
        self.anchor_id = str(inputs[0]['pact_question_id'])
        return super()._generate_and_score_completions(inputs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(model,inputs,return_outputs,num_items_in_batch)
        if self.anchor_id not in self.anchor_closed:
            return loss
        row = self.anchor_closed[self.anchor_id]
        current = log_scores(model,self.pact_processor,row,self.accelerator.device,
                             self.anchor_tokens,black=True)
        kl = blind_kl(current,self.anchor_reference[self.anchor_id])
        self.anchor_batch_kl.append(float(kl.detach()))
        # GRPO already scales its own loss by GAS. Accumulate one mean over the
        # closed questions of the optimizer update, before replay projection.
        return loss+self.anchor_weight*kl/self.anchor_closed_per_update

    @torch.no_grad()
    def audit_anchor(self, model, step):
        entries = []
        mode = model.training
        model.eval()
        try:
            for row in self.anchor_audit:
                real = log_scores(model,self.pact_processor,row,self.accelerator.device,self.anchor_tokens,black=False)
                black = log_scores(model,self.pact_processor,row,self.accelerator.device,self.anchor_tokens,black=True)
                reference = self.anchor_reference[str(row['id'])]
                entries.append((int(real.argmax())==0,int(black.argmax())==0,
                                float(blind_kl(black,reference)),torch.equal(black,reference)))
        finally:
            model.train(mode)
        n = len(entries)
        kl = max(0.,sum(r[2] for r in entries)/n)
        if step == 0 and self.anchor_reference_kind == 'stage_start' and not all(r[3] for r in entries):
            raise RuntimeError('stage-start anchor failed the zero-step bitwise reference check')
        return {'step':step,'audited_blind_kl':kl,'real_yes_fraction':sum(r[0] for r in entries)/n,
                'black_yes_fraction':sum(r[1] for r in entries)/n,'n':n}


class AnchorAudit(TrainerCallback):
    def __init__(self,trainer):
        self.trainer = trainer

    def on_train_begin(self,args,state,control,**kwargs):
        t = self.trainer
        model = t.model_wrapped
        if getattr(t,'v31_disable_trace_cache',False):
            use_on_demand_zero_fetch(model)
        t.prepare_anchor(model)
        t.anchor_audit_row = t.audit_anchor(model,0)
        if t.accelerator.is_main_process:
            write_json(t.anchor_dir/'blind_initial_audit.json',t.anchor_audit_row)

    def on_step_end(self,args,state,control,**kwargs):
        t = self.trainer
        n = len(t.anchor_batch_kl)
        row = {'step':state.global_step,'lambda_b':t.anchor_weight,'closed_questions':n,
               'training_blind_kl':sum(t.anchor_batch_kl)/n if n else None}
        t.anchor_batch_kl.clear()
        if state.global_step % t.anchor_cfg['audit_interval']==0:
            row.update(t.audit_anchor(t.model_wrapped,state.global_step))
            t.anchor_weight = update_weight(t.anchor_weight,row['audited_blind_kl'],t.anchor_cfg)
            row['next_lambda_b'] = t.anchor_weight
        t.anchor_audit_row = row


def main():
    """Prepare the base-reference fallback with its own lightweight process."""
    from trl.trainer.utils import RepeatSampler
    from .validate_development import load_checkpoint

    root,out = (Path(os.environ[k]) for k in ('ROOT','OUT'))
    cfg = json.loads((out/'protocol.json').read_text())
    stage = int(os.environ['STAGE'])
    task = 'pathvqa' if stage==2 else 'slake'
    rows = list(load_split(root/'data'/'prepared'/TASKS[task],'train'))
    sampler=RepeatSampler(rows,mini_repeat_count=8,seed=cfg['seed'])
    selected=stream_rows(rows,sampler,cfg['blind_anchor']['stream_updates']*4,8)
    model,processor=load_checkpoint(root/'models/base',0,cfg['seed'])
    tokens=candidate_tokens(processor.tokenizer,'pathvqa')
    ref=cache_reference(model,processor,(r for r in selected if binary_item(r)),tokens,0)
    dest=out/f's{stage}'/'private'
    dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(dest/'blind_reference.json',{'ids':[str(r['id']) for r in selected],
               'reference':'base','log_probs':ref})


if __name__=='__main__':
    main()
