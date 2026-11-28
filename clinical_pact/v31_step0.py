"""Frozen six-checkpoint PathVQA and SLAKE binary decision diagnostic."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from .data import load_split
from .scoring import normalize
from .score_retained_checkpoints import write_json
from .supervise_semantic_replay import run_workers
from .v3_memory import TASKS, candidate_tokens, fp32_scores

LABELS = ('yes', 'no')


def binary_metrics(log_probs, gold):
    pred = log_probs.argmax(axis=1)
    recalls = [float((pred[gold == i] == i).mean()) for i in range(2)]
    return {'n': len(gold), 'yes_n': int((gold == 0).sum()), 'no_n': int((gold == 1).sum()),
            'yes_recall': recalls[0], 'no_recall': recalls[1],
            'balanced_accuracy': sum(recalls)/2, 'yes_fraction': float((pred == 0).mean()),
            'mean_p_yes': float(np.exp(log_probs[:, 0]).mean())}


def mean_kl(actor, reference):
    return float(np.maximum(0, (np.exp(actor)*(actor-reference)).sum(axis=1)).mean())


def select_reference(pathvqa, cfg):
    evidence = {
        name: (pathvqa[name]['black']['kl_to_medbook_start'] >= cfg['min_black_kl']
               or pathvqa[name]['black']['yes_fraction'] >= cfg['min_black_yes_fraction'])
        for name in cfg['pathvqa_boundary_checkpoints']
    }
    candidates = [('medbook_start', 'stage_start'), ('base', 'base')]
    selected = next((ref for k,ref in candidates if pathvqa[k]['black']['mean_p_yes']
                     <= cfg['max_reference_black_mean_p_yes']), None)
    return {'observed_black_collapse': any(evidence.values()), 'evidence_by_checkpoint': evidence,
            'reference': selected, 'run_anchor': any(evidence.values()) and selected is not None}


def evaluate(out, cfg, lane):
    import torch
    from .validate_development import load_checkpoint

    torch.set_float32_matmul_precision('highest')
    root = Path(os.environ['ROOT'])
    cohorts = {}
    for task, expected in cfg['validation_binary_counts'].items():
        items = list(load_split(root/'data'/'prepared'/TASKS[task], 'validation'))
        rows = [item for item in items if normalize(item['answer']) in LABELS]
        if len(rows) != expected or len({x['id'] for x in rows}) != expected:
            raise ValueError(f'{task} binary validation cohort changed')
        cohorts[task] = rows
    assigned = os.environ.get('V31_PENDING_CHECKPOINTS')
    checkpoints = assigned.split(',') if assigned else cfg['card_lanes'][lane]
    if not set(checkpoints)<=cfg['checkpoints'].keys():
        raise ValueError('pending scoring includes an unregistered checkpoint')
    total = len(checkpoints)*sum(map(len,cohorts.values()))
    start, seen = time.monotonic(), 0
    for name in checkpoints:
        model, processor = load_checkpoint(root/cfg['checkpoints'][name],0,cfg['seed'])
        tokens = candidate_tokens(processor.tokenizer,'pathvqa')
        all_tasks = {}
        with torch.inference_mode():
            for task, rows in cohorts.items():
                all_tasks[task] = scores = {'gold': [], 'real': [], 'black': []}
                for item in rows:
                    scores['gold'].append(LABELS.index(normalize(item['answer'])))
                    for view in ('real','black'):
                        logits = fp32_scores(model, processor, item, 0, tokens, black_image=view=='black')
                        scores[view].append(logits.log_softmax(dim=0).tolist())
                    seen += 1
                    if seen%100 == 0 or seen == total:
                        seconds = time.monotonic()-start
                        forecast = seconds*total/seen
                        write_json(out/f'w{lane}_progress.json',{'checkpoint':name,'task':task,
                                   'processed':seen,'total':total,'projected_seconds':forecast})
                        if forecast > cfg['projected_wall_limit_seconds']:
                            raise RuntimeError('inference exceeds the frozen time forecast')
        write_json(out/'private'/f'{name}.json', all_tasks)
        del model


def aggregate(out, cfg):
    records = {name: json.loads((out/'private'/f'{name}.json').read_text())
               for name in cfg['checkpoints']}
    tasks = {}
    for task, n in cfg['validation_binary_counts'].items():
        base = records['base'][task]
        shared = records['medbook_start'][task]
        gold = np.asarray(base['gold'])
        refs = {k: np.asarray(records[k][task]['black']) for k in ('base','medbook_start')}
        scores = {}
        for name, payload in records.items():
            row = payload[task]
            if row['gold'] != base['gold'] or len(gold) != n or shared['gold'] != base['gold']:
                raise ValueError('checkpoint scores are not aligned to the frozen cohort')
            real, black = (np.asarray(row[k]) for k in ('real','black'))
            for matrix in (real,black):
                if matrix.shape != (n,2) or not np.isfinite(matrix).all():
                    raise ValueError('invalid binary log probabilities')
            scores[name] = {'real':binary_metrics(real,gold),'black':binary_metrics(black,gold)}
            scores[name]['black'].update({f'kl_to_{k}':mean_kl(black,v) for k,v in refs.items()})
            scores[name]['image_dependence'] = (scores[name]['real']['balanced_accuracy']
                                                 - scores[name]['black']['balanced_accuracy'])
        tasks[task] = scores
    decision = select_reference(tasks['pathvqa'],cfg)
    write_json(out/'v31_step0_result.json',{'tasks':tasks,'decision':decision})
    lines=['# PACT-Med v3.1 Step 0 推理检查','',
           f"黑图可观察塌缩为 {decision['observed_black_collapse']}，盲输入参照为 {decision['reference']}。",
           f"Step 1 运行盲输入锚定组为 {decision['run_anchor']}。", '',
           '| 任务 | 检查点 | 真实图平衡准确率 | 黑图平衡准确率 | 真实图 yes 率 | 黑图 yes 率 | 黑图平均 p(yes) | KL 至基座 | KL 至共享起点 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for task, scores in tasks.items():
        for name, x in scores.items():
            a,b=x['real'],x['black']
            lines.append(f"| {task} | {name} | {a['balanced_accuracy']:.2%} | {b['balanced_accuracy']:.2%} | "
                         f"{a['yes_fraction']:.2%} | {b['yes_fraction']:.2%} | {b['mean_p_yes']:.4f} | "
                         f"{b['kl_to_base']:.4f} | {b['kl_to_medbook_start']:.4f} |")
    (out/'V31_STEP0_RESULT_ZH.md').write_text('\n'.join(lines)+'\n')


def main():
    out = Path(os.environ['OUT'])
    cfg = json.loads((out/'protocol.json').read_text())
    if os.environ.get('PHASE') == 'evaluate':
        evaluate(out,cfg,int(os.environ['LANE']))
        return
    if os.environ.get('V31_RESUME_FROM'):
        resume(out,cfg,Path(os.environ['V31_RESUME_FROM']))
        return
    clock = {'started':time.time()}
    clock['deadline'] = clock['started']+cfg['max_wall_seconds']
    with (out/'clock.json').open('x') as stream:
        json.dump(clock,stream)
    cards = os.environ['GPU_ASSIGNMENT'].split(',')
    if cards != ['5','3']:
        raise ValueError('only GPU 5 and GPU 3 are assigned')
    memory = subprocess.check_output(['nvidia-smi','-i',','.join(cards),'--query-gpu=memory.free',
                                      '--format=csv,noheader,nounits'],text=True)
    if len(memory.splitlines())!=2 or min(map(int,memory.splitlines())) < cfg['minimum_free_mib']:
        raise RuntimeError('insufficient memory for the assigned inference lanes')
    (out/'private').mkdir(mode=0o700)
    workers=[{'MODULE':'clinical_pact.v31_step0','PHASE':'evaluate','LANE':str(i),
              'CUDA_VISIBLE_DEVICES':gpu} for i,gpu in enumerate(cards)]
    write_json(out/'progress.json',{'phase':'inference','state':'running','workers':2})
    stage = run_workers(out,cfg,0,workers,clock['deadline'])
    write_json(out/'status.json',stage)
    if stage['reason']!='completed':
        write_json(out/'progress.json',{'phase':'inference','state':stage['reason']})
        raise SystemExit(1)
    aggregate(out,cfg)
    write_json(out/'progress.json',{'phase':'completed','state':'awaiting_step1'})


def resume(out,cfg,original):
    clock = json.loads((original/'clock.json').read_text())
    write_json(out/'clock.json',clock)
    write_json(out/'progress.json',{'phase':'waiting_for_retained_gpu5_lane'})
    while True:
        state = json.loads((original/'manual_stop.json').read_text())
        if state['gpu5'] != 'running':
            break
        if time.time() >= clock['deadline']:
            raise RuntimeError('the retained lane exceeded its original deadline')
        time.sleep(10)
    if state['gpu5'] != 'worker_exit':
        raise RuntimeError('the retained lane exited at a resource limit')
    private = out/'private'
    private.mkdir(mode=0o700)
    for name in cfg['checkpoints']:
        item = original/'private'/f'{name}.json'
        if item.is_file():
            shutil.copyfile(item,private/item.name)
    pending = [k for k in cfg['checkpoints'] if not (private/f'{k}.json').exists()]
    write_json(out/'progress.json',{'phase':'inference','pending':pending,'gpu':5})
    if pending:
        memory = ['nvidia-smi','-i','5','--query-gpu=memory.free','--format=csv,noheader,nounits']
        while int(subprocess.check_output(memory,text=True)) < cfg['minimum_free_mib']:
            if time.time() >= clock['deadline']:
                raise RuntimeError('GPU 5 could not resume within the original deadline')
            time.sleep(15)
        workers = [{'MODULE':'clinical_pact.v31_step0','PHASE':'evaluate','LANE':'0','CUDA_VISIBLE_DEVICES':'5',
                    'V31_PENDING_CHECKPOINTS':','.join(pending)}]
        stage = run_workers(out,cfg,0,workers,clock['deadline'])
        write_json(out/'status.json',stage)
        if stage['reason']!='completed':
            write_json(out/'progress.json',{'phase':'inference','state':stage['reason']})
            raise SystemExit(1)
    aggregate(out,cfg)
    write_json(out/'status.json',{'reason':'completed','reused_checkpoints':len(cfg['checkpoints'])-len(pending)})
    write_json(out/'progress.json',{'phase':'completed','state':'awaiting_step1'})


if __name__ == '__main__':
    main()
