"""A fixed-stream supervised GSPO training or endpoint evaluation worker."""
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import time

from .score_retained_checkpoints import write_json
from .testtime.choices import choice_view_k, extract_letter, letter_tokens
from .testtime.decision_diagnostic import choice_logits, summarize
from .testtime.pilot_eval import greedy_letter
from .testtime.probe import input_for
from .testtime.tt_data import UnlabeledItem, load_labeled_eval


def item_from(row):
    return UnlabeledItem(row['id'],Path(row['image']),row['question'],tuple(row['options']),
                         row['letters'],row['source_dataset'])


def cohorts(study,cfg):
    root=Path(os.environ['OMNI_DATA'])
    ids=json.loads((study/'private'/'splits.json').read_text())['eval_ids']
    held={cfg['first_task'],cfg['second_task']}
    for name,ordered in ids.items():
        kind='train' if name in held else 'validation'
        source=root/f'MedicalVQA_{name}'
        rows=load_labeled_eval(source,kind,include_ids=set(ordered))
        index={item.id:(item,label) for item,label in rows}
        if len(index)!=len(ordered):
            raise ValueError('validation membership does not match the fixed split')
        yield name,[index[i] for i in ordered]


def evaluate(study,out,cfg,trial):
    import torch
    from .validate_development import load_checkpoint

    started=time.monotonic()
    model,processor=load_checkpoint(trial['checkpoint'],0,cfg['seed'])
    prefix=cfg['assistant_prefix']
    lookup={s:letter_tokens(processor.tokenizer,s,prefix) for s in ('AB','ABC','ABCD')}
    greedy=deepcopy(model.generation_config)
    for k,v in dict(do_sample=False, num_beams=1, num_return_sequences=1, temperature=1.,top_k=0,top_p=1.,
                    repetition_penalty=1.,max_new_tokens=cfg['training']['max_completion_length'],use_cache=True).items():
        setattr(greedy,k,v)
    results, raw = {}, {}
    done=0
    held={cfg['first_task'],cfg['second_task']}
    total=2*cfg['holdout_questions']+6*cfg['other_validation_questions']
    greedy_tasks=trial.get('greedy_tasks',held)
    with torch.inference_mode():
        for task,rows in cohorts(study,cfg):
            raw[task]=data={'real':[],'black':[]}
            generated=correct=valid=0
            for item,gold in rows:
                spec=lookup[item.letters]
                for name in ('real','black'):
                    scores=choice_logits(model,processor,item,cfg['prompt'],prefix,*spec,name=='black')
                    confidence,index=scores.softmax(0).max(0)
                    answer=item.letters[int(index)]
                    record={'id':item.id,'letter':answer,'correct':answer==gold,'confidence':float(confidence)}
                    if name=='real' and trial.get('save_legal_logits'):
                        record['logits']=scores.tolist()
                    data[name].append(record)
                if task in greedy_tasks:
                    inputs=input_for(processor,item,cfg['prompt'])
                    answer=greedy_letter(model,processor.tokenizer,inputs,item.letters,greedy)
                    generated+=1
                    valid+=answer is not None
                    correct+=answer==gold
                done+=1
                if done%100==0 or done==total:
                    write_json(out/'evaluation_progress.json',{'task':task,'n':done,'total':total,
                               'elapsed_seconds':time.monotonic()-started})
            results[task]={label:summarize(records,cfg) for label,records in data.items()}
            if generated:
                results[task]['greedy']={'n':generated,'correct':correct,'valid':valid,'accuracy':correct/generated}
    if trial['id']=='E0':
        for view,k in cfg['frozen_dermoscopy_correct'].items():
            if results[cfg['first_task']][view]['correct']!=k:
                raise ValueError('frozen Dermoscopy assay failed the exact denominator and numerator check')
    write_json(out/'private'/'predictions.json',raw)
    write_json(out/'evaluation.json',{'tasks':results,'seconds':time.monotonic()-started,
               'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20})


def gold_reward(completions,gold_letter,legal_letters,**kwargs):
    return [float(extract_letter(value[0]['content'] if isinstance(value,list) else value,legal)==target)
            for value,target,legal in zip(completions,gold_letter,legal_letters,strict=True)]


def question_groups(rows):
    groups=[]
    for row in rows:
        item=item_from(row)
        variants=[]
        for offset in range(len(item.letters)):
            view,mapping=choice_view_k(item,offset)
            target=mapping[item.letters.index(row['gold'])]
            variants.append((view,item.letters.index(target)))
        groups.append(variants)
    return groups


def choose_memory_partition(groups, fraction, seed):
    if len(groups)<2 or not 0.<fraction<1.:
        raise ValueError('the replay and audit parties need disjoint eligible questions')
    n=max(1,min(len(groups)-1,round(len(groups)*fraction)))
    chosen=set(random.Random(seed).sample(range(len(groups)),n))
    return tuple([view for j,group in enumerate(groups) if (j in chosen)==audit for view in group]
                 for audit in (False,True))


def train(study,out,cfg,trial):
    import torch
    import torch.distributed as dist
    from transformers import AutoProcessor, set_seed
    from .blind_anchor import use_on_demand_zero_fetch
    from .matched_controls import FixedPromptControlTrainer, control_training_args
    from .strategy_cycle import StrategyCycle
    from .testtime.pilot_train import TrainingStream
    from .v3_memory import fp32_score_inputs, margin
    from .v3_train import StepTiming, V3Trainer

    class LabeledStream(TrainingStream):
        def __init__(self, rows):
            super().__init__([item_from(row) for row in rows])
            self.gold=[r['gold'] for r in rows]
        def __getitem__(self, index):
            row=super().__getitem__(index)
            return {**row,'pact_question_id':row['tt_id'],'gold_letter':self.gold[index],
                    'legal_letters':row['tt_letters']}

    class MCQMemoryTrainer(V3Trainer):
        def __init__(self,*args,**kwargs):
            FixedPromptControlTrainer.__init__(self,*args,old_records=[],control_arm='plain_gspo',**kwargs)
            self.stage,self.out=3,out
            self.kinds=(cfg['first_task'],)
            self.new_kind=self.kinds[0]
            self.spec={**cfg['memory'],'seed':trial['seed'],'single_gpu':True,'projection':True,'anchored':True,
                       'memory_audit_fraction':cfg['memory']['audit_fraction']}
            self.dynamic_sampling=False
            self._dynamic_verifier_inputs=None
            self.fisher=None
            self.records,self.partitions,self.cohort_summary,self.memory_status={},{},{},{}
            self.weights={self.new_kind:0.}
            self.gradient_history=[]
            self.initialized=False
            self.bound_step=None
            candidates=json.loads((study/'private'/'memory_candidates.json').read_text())
            self.groups=question_groups(candidates)
            self.views=[v for group in self.groups for v in group]
            self.tokens={s:letter_tokens(self.pact_processor.tokenizer,s,cfg['assistant_prefix'])
                         for s in ('AB','ABC','ABCD')}

        def _scores(self,model,kind,index):
            item,gold=self.views[index]
            x=input_for(self.pact_processor,item,cfg['prompt'],assistant_prefix=cfg['assistant_prefix'])
            return fp32_score_inputs(model,x,self.accelerator.device,self.tokens[item.letters]),gold

        def _calibrate(self,model,kind):
            at=0
            eligible=[]
            for group in self.groups:
                scores=[]
                for i in range(at,at+len(group)):
                    value,target=self._scores(model,kind,i)
                    gap=float(margin(value,target))
                    if not bool(value.isfinite().all()):
                        raise FloatingPointError('nonfinite rotated candidate score')
                    scores.append((i,gap))
                at+=len(group)
                if all(g>0 for _,g in scores):
                    eligible.append(scores)
            replay,audit=choose_memory_partition(eligible,self.spec['audit_fraction'],cfg['split_seed'])
            self.records[kind]=sorted(replay+audit)
            self.partitions[kind]=(replay,audit)
            self.cohort_summary[kind]={'candidates':len(self.groups),'questions':len(eligible),
               'replay_views':len(replay),'audit_only_views':len(audit)}

    torch.cuda.set_device(0)
    dist.init_process_group('nccl')
    torch.set_float32_matmul_precision('highest')
    set_seed(trial['seed'])
    root=Path(os.environ['ROOT'])
    start=Path(trial['start'])
    processor=AutoProcessor.from_pretrained(root/'models/base',local_files_only=True,
                   min_pixels=128*28*28,max_pixels=512*28*28)
    processor.tokenizer.padding_side='left'
    rows=json.loads((study/'private'/f"train_{trial['task']}.json").read_text())
    if len(rows)!=trial.get('train_questions',cfg['train_questions']):
        raise ValueError('unexpected frozen training stream length')
    training_dir=out/'train'
    training_dir.mkdir(exist_ok=True)
    args=control_training_args(training_dir,trial['updates'],trial['seed'],single_gpu=True,kl_beta=trial['beta'])
    args.shuffle_dataset=False
    args.torch_empty_cache_steps=1
    common=dict(model=str(start),args=args,processing_class=processor,reward_funcs=gold_reward,
                train_dataset=LabeledStream(rows),strategy_cycle=StrategyCycle(('','')),
                refresh_factory=None,processor=processor)
    if trial['memory']:
        from transformers import TrainerCallback
        klass=MCQMemoryTrainer
        trainer=klass(**common)
        class MemoryFetch(TrainerCallback):
            def on_train_begin(self,args,state,control,**kwargs):
                use_on_demand_zero_fetch(trainer.model_wrapped)
        trainer.add_callback(MemoryFetch())
        (out/'s3').mkdir(exist_ok=True)
    else:
        trainer=FixedPromptControlTrainer(**common,old_records=[],control_arm='plain_gspo')
    if trial['beta']:
        ref=getattr(trainer.ref_model,'module',trainer.ref_model)
        if ref is None or Path(ref.config._name_or_path).resolve()!=start.resolve():
            raise ValueError('native KL reference must match the E1 checkpoint')
    clock=json.loads((out/'clock.json').read_text())
    trainer.add_callback(StepTiming(training_dir,clock,{**cfg,'updates':trial['updates']},3))
    trainer.train()
    if trainer.state.global_step!=trial['updates']:
        raise ValueError('short training cannot serve as an endpoint')
    if not trial.get('acceptance'):
        trainer.save_model(str(out/'model'))
    if dist.get_rank()==0:
        result={'updates':trainer.state.global_step,'audits':trainer.audit_history,
                'projection_updates':sum(r['projection_triggered'] for r in getattr(trainer,'gradient_history',[]))}
        write_json(out/'training.json',result)
    trainer.accelerator.wait_for_everyone()
    dist.destroy_process_group()


def main():
    study=Path(os.environ['STUDY_OUT'])
    out=Path(os.environ['OUT'])
    cfg=json.loads((study/'protocol.json').read_text())
    trial=json.loads((out/'trial.json').read_text())
    if os.environ['PHASE']=='train':
        train(study,out,cfg,trial)
    else:
        evaluate(study,out,cfg,trial)


if __name__=='__main__':
    main()
