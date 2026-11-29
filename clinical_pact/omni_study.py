"""Execute and report the bounded OmniMedVQA feasibility window."""
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import time

import numpy as np

from .omni_trial import cohorts
from .score_retained_checkpoints import write_json
from .supervise_semantic_replay import run_workers
from .testtime.replication import image_paired_interval


def read(path):
    return json.loads(path.read_text())


def acquisition(paired,cfg):
    return (paired['estimate']+1e-12>=cfg['min_acquisition_gain']
            and paired['ci95'][0]>0.)


def study_decisions(config, matrix, paired):
    first,second=(config[k] for k in ('first_task','second_task'))
    acquire={}
    for e,task in (('E1',first),('E2',second)):
        if (key:=f'{e}-E0') in paired:
            effect=paired[key][task]['real']
            acquire[e]={'task':task,'passed':acquisition(effect,config),'paired':effect}
    other={}
    interference=None
    if 'E1-E0' in paired:
        delta={k:t['real']['estimate'] for k,t in paired['E1-E0'].items() if k not in (first,second)}
        average=statistics.mean(delta.values())
        interference={'macro_delta':average,'by_modality':delta,
            'detected':average<=-config['cross_modal_macro_drop']+1e-12
               or min(delta.values())<=-config['cross_modal_single_drop']+1e-12}
    forgetting=None
    if 'E3-E1' in paired:
        p=paired['E3-E1'][first]['real']
        forgetting={'paired':p,'detected':p['estimate']<=-config['min_forgetting_drop']+1e-12 or p['ci95'][1]<0.}
    for e in matrix:
        if e=='E0':
            continue
        targets=(first,) if e in ('E1','E6') else (second,) if e=='E2' else (first,second)
        for task in targets:
            now=matrix[e]['tasks'][task]
            base=matrix['E0']['tasks'][task]
            change=now['real']['accuracy']-now['black']['accuracy']-base['real']['accuracy']+base['black']['accuracy']
            other.setdefault(e,{})[task]={'image_dependence_delta':change,
                'shortcut_flag':change < -config['max_image_dependence_drop']-1e-12}
    controls={}
    for e in ('E4','E5'):
        if (k:=f'{e}-E3') in paired:
            controls[e]={'first_task_retention_change':paired[k][first]['real'],
                         'second_task_plasticity_change':paired[k][second]['real']}
    if len(acquire)==2 and not any(a['passed'] for a in acquire.values()):
        route='neither_modality_learned'
    elif forgetting is not None and not forgetting['detected'] and interference and not interference['detected']:
        route='forgetting_and_interference_not_demonstrated'
    else:
        route='feasibility_evidence'
    return {'acquisition':acquire,'forgetting':forgetting,'cross_modal_interference':interference,
            'image_dependency_checks':other,'retention_controls':controls,
            'seed_variation':paired.get('E6-E1',{}).get(first,{}).get('real'),
            'sequential_second_task_vs_standalone':paired.get('E3-E2',{}).get(second,{}).get('real'),
            'route':route}


def comparisons(out,cfg,rows,cache):
    reference={task:([item.id for item,_ in data],[str(item.image) for item,_ in data]) for task,data in rows}
    for earlier,later in itertools.combinations(list(read(out/'checkpoints.json')),2):
        # Use stable named comparisons even when E3 is executed before E2.
        left,right=(earlier,later) if int(earlier[1:])>int(later[1:]) else (later,earlier)
        key=f'{left}-{right}'
        if key in cache:
            continue
        a,b=(read(out/e/'private'/'predictions.json') for e in (left,right))
        pair={}
        for task,(ids,images) in reference.items():
            pair[task]={}
            for view in ('real','black'):
                aa,bb=a[task][view],b[task][view]
                if [r['id'] for r in aa]!=ids or [r['id'] for r in bb]!=ids:
                    raise ValueError('comparison samples differ from the frozen cohort')
                if not ids:
                    raise ValueError('empty comparison cohort')
                differences=np.asarray([int(x['correct'])-int(y['correct']) for x,y in zip(aa,bb,strict=True)])
                pair[task][view]=image_paired_interval(differences,images,cfg)
        cache[key]=pair


def report(out, cfg, matrix, pair, pending):
    checks=study_decisions(cfg,matrix,pair)
    outcome={'split':read(out/'split_summary.json'),'checkpoints':matrix,'pairs':pair,
             'rules':checks,'unfinished':pending}
    write_json(out/'omni_feasibility_result.json',outcome)
    lines=['# OmniMedVQA 影像模态持续学习可行性','',
           f"顺序为 {cfg['first_task']} → {cfg['second_task']}。每个检查点在同一批题上评测。",
           '', '| 检查点 | '+' | '.join(cfg['validation_sizes'])+' |',
           '|---|'+'---:|'*len(cfg['validation_sizes'])]
    for e,res in matrix.items():
        values=[f"{res['tasks'][k]['real']['accuracy']:.2%} / {res['tasks'][k]['black']['accuracy']:.2%}"
                for k in cfg['validation_sizes']]
        lines.append('| '+' | '.join([e,*values])+' |')
    lines+=['','表内每格依次为真实图和黑图强制选择准确率。','',
            '| 检查点 | 模态 | 高置信误答 | 置信前 25% 准确率 | 贪心生成准确率 |',
            '|---|---|---:|---:|---:|']
    for e,res in matrix.items():
        for k in (cfg['first_task'],cfg['second_task']):
            r=res['tasks'][k]
            a=r['real']
            lines.append(f"| {e} | {k} | {a['high_confidence_wrong']}/{a['n']} | "
                         f"{a['selective_accuracy']['0.25']['accuracy']:.2%} | {r['greedy']['accuracy']:.2%} |")
    lines.extend(['',f"当前判读为 `{checks['route']}`。配对区间、图像依赖和各运行耗时显存见聚合 JSON。",''])
    for k,v in pending.items():
        lines.append(f"- {k} 为 `{v}`。")
    (out/'OMNI_FEASIBILITY_RESULT_ZH.md').write_text('\n'.join(lines)+'\n')


def study(out):
    cfg=read(out/'protocol.json')
    cards=os.environ['GPU_ASSIGNMENT'].split(',')
    if cards!=cfg['gpu_order'] or cards!=['5']:
        raise ValueError('this feasibility window uses the authorized single GPU 5')
    window_start=time.time()
    window_end=window_start+cfg['window_seconds']
    with (out/'clock.json').open('x') as ofile:
        json.dump({'started':window_start,'deadline':window_end},ofile)
    root=Path(os.environ['ROOT'])
    base=root/'models/base'
    validation=list(cohorts(out,cfg))
    durations=[]
    matrix={}
    paired={}
    pending=dict.fromkeys(cfg['priority'],'queued')

    def progress(**flags):
        write_json(out/'progress.json',{**flags,'jobs':pending})

    def eligible_wait(e, needed, latest):
        command=['nvidia-smi','-i',cards[0],'--query-gpu=memory.free','--format=csv,noheader,nounits']
        while time.time()<latest:
            if int(subprocess.check_output(command,text=True))>=needed:
                return True
            progress(phase=e,state='waiting_for_memory',required_mib=needed)
            time.sleep(30)
        return False

    def launch(e, name, *, task=None, start=base, beta=0., memory=False, acceptance=False, seed=None):
        gpu=cards[0]
        start_at=time.time()
        limit=min(start_at+cfg['max_wall_seconds'],window_end)
        if limit<=start_at:
            return 'window_closed'
        location=out/name
        location.mkdir(mode=0o700)
        (location/'private').mkdir(mode=0o700)
        (location/'cache').mkdir(mode=0o700)
        updates=cfg['memory']['preflight_updates'] if acceptance else cfg['updates']
        trial={'id':e,'start':str(start),'task':task,'beta':beta,'seed':seed or cfg['seed'],
               'updates':updates,'memory':memory,'acceptance':acceptance,'checkpoint':str(start)}
        write_json(location/'clock.json',{'started':start_at,'deadline':limit})
        write_json(location/'trial.json',trial)
        local={'MODULE':'clinical_pact.omni_trial','OUT':str(location),'STUDY_OUT':str(out),
               'CUDA_VISIBLE_DEVICES':gpu,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True'}
        for key in ('HF_HOME','TMPDIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR'):
            local[key]=str(location/'cache')
        phases=[]
        if task:
            progress(phase=e,state='acceptance' if acceptance else 'training')
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0))
                port=str(sock.getsockname()[1])
            train={**local,'PHASE':'train','RANK':'0','LOCAL_RANK':'0','WORLD_SIZE':'1',
                   'MASTER_ADDR':'127.0.0.1','MASTER_PORT':port}
            phases.append(run_workers(location,cfg,0,[train],limit))
            if not acceptance:
                trial['checkpoint']=str(location/'model')
                write_json(location/'trial.json',trial)
        if not acceptance and all(p['reason']=='completed' for p in phases):
            progress(phase=e,state='evaluation')
            phases.append(run_workers(location,cfg,len(phases),[{**local,'PHASE':'evaluate'}],limit))
        bad=next((p['reason'] for p in phases if p['reason']!='completed'),None)
        write_json(location/'status.json',{'reason':bad or 'completed','phases':phases})
        if bad:
            return bad
        if acceptance:
            rows=read(location/'train/timing.json')
            memory_report=read(location/'s3/audit.json')['audits'][0]['tasks'][cfg['first_task']]
            if len(rows)!=updates or memory_report['flips'] or memory_report['replay']['flips'] or memory_report['audit_only']['flips']:
                return 'memory_acceptance_failed'
            write_json(location/'acceptance.json',{'steps':updates,'audit_at_start':memory_report,
                        'peak_reserved_mib':max(max(r['peak_reserved_bytes']) for r in rows)/2**20})
            return 'completed'
        value=read(location/'evaluation.json')
        value['evaluation_peak_reserved_mib']=value.pop('peak_reserved_mib')
        value['evaluation_seconds']=value.pop('seconds')
        value['wall_seconds']=time.time()-start_at
        if task:
            t=read(location/'train/timing.json')
            value['training']={'seconds':sum(r['seconds'] for r in t),
                'peak_allocated_mib':max(max(r['peak_allocated_bytes']) for r in t)/2**20,
                'peak_reserved_mib':max(max(r['peak_reserved_bytes']) for r in t)/2**20,
                **read(location/'training.json')}
            durations.append(value['wall_seconds'])
        matrix[e]=value
        write_json(out/'checkpoints.json',list(matrix))
        comparisons(out,cfg,validation,paired)
        return 'completed'

    first,second=cfg['first_task'],cfg['second_task']
    for e in cfg['priority']:
        expected=(max(durations)*1.1 if durations else cfg['window_admission_initial_seconds'])
        if e=='E5':
            expected=max(expected,cfg['window_admission_memory_seconds'])
        guard=cfg['evaluation_minimum_free_mib'] if e=='E0' else cfg['kl_minimum_free_mib'] if e=='E4' else cfg['training_minimum_free_mib']
        findings=study_decisions(cfg,matrix,paired)
        if e!='E0' and 'E0' not in matrix:
            pending[e]='frozen_assay_failed'
        elif e in ('E3','E4','E5') and not findings['acquisition'].get('E1',{}).get('passed'):
            pending[e]='first_modality_gate_not_met'
        elif e=='E5' and read(out/'split_summary.json')['memory_candidates']!=cfg['memory']['candidate_questions']:
            pending[e]='insufficient_disjoint_memory_candidates'
        elif findings['route'] in ('neither_modality_learned','forgetting_and_interference_not_demonstrated'):
            pending[e]='development_stop'
        elif time.time()+expected>=window_end:
            pending[e]='deferred_to_next_window'
        elif not eligible_wait(e,guard,window_end-expected):
            pending[e]='deferred_waiting_for_memory'
        else:
            options={}
            if e in ('E1','E6'):
                options.update(task=first,seed=cfg['replication_seed'] if e=='E6' else cfg['seed'])
            elif e=='E2':
                options.update(task=second)
            elif e in ('E3','E4','E5'):
                options.update(task=second,start=out/'E1'/'model',beta=cfg['training']['kl_control_beta'] if e=='E4' else 0.,
                               memory=e=='E5')
            if e=='E5':
                accepted=launch(e,'check',acceptance=True,**options)
                if accepted!='completed':
                    pending[e]=accepted
                    report(out,cfg,matrix,paired,pending)
                    continue
            pending[e]=launch(e,e,**options)
        report(out,cfg,matrix,paired,pending)
        write_json(out/'status.json',{'state':'window_active','evaluated':list(matrix),'jobs':pending})
    progress(phase='completed',state='finished')
    write_json(out/'status.json',{'state':'finished','evaluated':list(matrix),'jobs':pending,
               'stopped_at':datetime.now(timezone.utc).isoformat()})


def main():
    out=Path(os.environ['OUT'])
    try:
        study(out)
    except Exception as exc:
        write_json(out/'failure.json',{'type':type(exc).__name__,'message':str(exc)})
        raise


if __name__=='__main__':
    main()
