"""Recover full legal-choice logits for the frozen real-image evaluation."""
import json
import os
from pathlib import Path
import random
import subprocess
import time

from .omni_trial import cohorts
from .score_retained_checkpoints import write_json
from .supervise_semantic_replay import run_workers
from .testtime.choices import letter_tokens
from .testtime.probe import input_for


def split_by_image(paths, seed):
    groups=sorted(set(map(str,paths)))
    if len(groups)<2:
        raise ValueError('split requires both fitting and testing images')
    random.Random(seed).shuffle(groups)
    fitting=set(groups[:len(groups)//2])
    return [str(path) in fitting for path in paths]


def collect(out,study,protocol):
    import torch
    from .validate_development import load_checkpoint

    cfg=json.loads((study/'protocol.json').read_text())
    source=Path(os.environ['ROOT'])
    rows=list(cohorts(study,cfg))
    total=len(protocol['endpoints'])*sum(len(items) for _,items in rows)
    counter=0
    started=time.monotonic()
    manifest={}
    for task,items in rows:
        paths=[str(item.image) for item,_ in items]
        flags=split_by_image(paths,protocol['split_seed'])
        manifest[task]={'ids':[item.id for item,_ in items],'images':paths,'fit':flags,
                        'gold':[item.letters.index(label) for item,label in items]}
    private=out/'private'
    write_json(private/'fit_test.json',manifest)
    prefix=cfg['assistant_prefix']
    maximum=0.
    for arm in protocol['endpoints']:
        start=source/'models/base' if arm=='E0' else study/arm/'model'
        if json.loads((study/arm/'status.json').read_text())['reason']!='completed':
            raise ValueError(f'{arm} endpoint is not verified')
        old=json.loads((study/arm/'private'/'predictions.json').read_text())
        model,processor=load_checkpoint(start,0,cfg['seed'])
        lookup={s:letter_tokens(processor.tokenizer,s,prefix) for s in ('AB','ABC','ABCD')}
        result={}
        with torch.inference_mode():
            for task,items in rows:
                previous=old[task]['real']
                if [r['id'] for r in previous]!=manifest[task]['ids']:
                    raise ValueError('saved endpoint prediction order differs from the cohort')
                logits=[]
                for (item,gold),prev in zip(items,previous,strict=True):
                    ids,options=lookup[item.letters]
                    x=input_for(processor,item,cfg['prompt'],assistant_prefix=prefix)
                    if x['input_ids'][0,-len(ids):].tolist()!=ids:
                        raise ValueError('forced-choice prefix changed')
                    scores=model(**x,logits_to_keep=1,use_cache=False).logits[0,-1,options].float()
                    if not bool(scores.isfinite().all()):
                        raise FloatingPointError('nonfinite legal option scores')
                    confidence,pred=scores.softmax(0).max(0)
                    difference=abs(float(confidence)-prev['confidence'])
                    maximum=max(maximum,difference)
                    if item.letters[int(pred)]!=prev['letter'] or difference>1e-6:
                        raise ValueError(f'{arm} {task} logits do not reproduce the prior real-image predictions')
                    logits.append(scores.tolist())
                    counter+=1
                    if counter%100==0:
                        write_json(out/'worker_progress.json',{'checkpoint':arm,'task':task,'n':counter,
                                  'total':total,'seconds':time.monotonic()-started})
                result[task]=logits
        write_json(private/f'{arm}.json',result)
        del model
        torch.cuda.empty_cache()
    write_json(out/'inference_result.json',{'n':counter,'max_confidence_difference':maximum,
                'seconds':time.monotonic()-started,
                'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20})


def main():
    out,study=(Path(os.environ[k]) for k in ('OUT','STUDY_OUT'))
    cfg=json.loads((out/'protocol.json').read_text())
    if os.environ.get('PHASE')=='collect':
        collect(out,study,cfg)
        return
    gpu=str(cfg['gpu'])
    start=time.time()
    deadline=start+cfg['max_wall_seconds']
    with (out/'clock.json').open('x') as f:
        json.dump({'started':start,'deadline':deadline},f)
    write_json(out/'progress.json',{'phase':'waiting_for_memory','gpu':int(gpu)})
    command=['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']
    while int(subprocess.check_output(command,text=True))<cfg['minimum_free_mib']:
        if time.time()>=deadline:
            raise RuntimeError('insufficient inference memory within the approved window')
        time.sleep(20)
    (out/'private').mkdir(mode=0o700)
    write_json(out/'progress.json',{'phase':'collecting_logits','gpu':int(gpu)})
    settings={'MODULE':'clinical_pact.omni_temperature_collect','PHASE':'collect',
              'CUDA_VISIBLE_DEVICES':gpu}
    status=run_workers(out,cfg,0,[settings],deadline)
    write_json(out/'collection_status.json',status)
    if status['reason']!='completed':
        raise SystemExit(1)
    write_json(out/'progress.json',{'phase':'logits_collected','gpu_workers':0})


if __name__=='__main__':
    main()
