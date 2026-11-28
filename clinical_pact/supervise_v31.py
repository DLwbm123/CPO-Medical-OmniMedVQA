"""Dispatch the frozen v3.1 gates on the two assigned single-card lanes."""
import os
from pathlib import Path
import socket
import subprocess
import time

from .score_retained_checkpoints import write_json
from .supervise_semantic_replay import BOOTSTRAP, run_workers
from .v31_metrics import (first_seed_gate, main_gate, paired_retention, read, run_metrics,
                          step1_decision, step1_metrics)


def memory_cards(cards, required):
    output = subprocess.check_output(['nvidia-smi','-i',','.join(cards),
               '--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    free = {gpu.strip():int(mib) for gpu,mib in (line.split(',') for line in output.splitlines())}
    return all(free.get(card,0)>=needed for card,needed in zip(cards,required,strict=True))


def port_number():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0))
        return str(listener.getsockname()[1])


def dispatch(out):
    root = Path(os.environ['ROOT'])
    step0_run = Path(os.environ['V31_STEP0_OUT'])
    cards = os.environ['GPU_ASSIGNMENT'].split(',')
    if cards != ['5','3']:
        raise ValueError('this queue is authorized only on physical GPUs 5 and 3')
    step1 = read(out/'v31_step1_protocol.json')
    main = read(out/'v31_main_protocol.json')

    def mark(phase, **values):
        write_json(out/'progress.json',{'phase':phase,**values})

    def complete(outcome, **values):
        result = {'reason':'completed','outcome':outcome,**values}
        write_json(out/'status.json',result)
        mark('completed',outcome=outcome)

    def wait_cards(phase, devices, needed):
        deadline = time.time()+4*3600
        while not memory_cards(devices,needed):
            mark(phase,state='waiting_for_memory',cards=devices,minimum_free_mib=needed)
            if time.time()>=deadline:
                raise RuntimeError(f'{phase} could not acquire the required memory')
            time.sleep(30)

    def profile(name, seed, *, mode, anchor, kl, stage=3, smoke=False, **options):
        overrides = {**main,'seed':seed,'mode':mode,'stop_stage':stage,'v31':True,
                     'r1_beta':step1['kl_beta'] if kl else 0.,
                     'enable_blind_anchor':anchor,'blind_reference':ref,
                     'minimum_free_mib':65000 if kl else 60000,**options}
        if smoke:
            overrides.update(updates=step1['acceptance_steps'],v31_acceptance=True,
                             max_wall_seconds=3600,output_guard_bytes=2_000_000_000)
        return name,overrides

    tests = out/'check'
    proof = tests/'projection_check.json'
    if not proof.exists():
        tests.mkdir()
        wait_cards('projection_padding_check',cards,[3000,3000])
        mark('projection_padding_check',state='running')
        test_workers = [dict(MODULE='clinical_pact.projection_check',OUT=str(tests),CUDA_VISIBLE_DEVICES=','.join(cards),
                             RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',MASTER_ADDR='127.0.0.1')
                        for rank in range(len(cards))]
        port = port_number()
        for worker in test_workers:
            worker['MASTER_PORT'] = port
        test_clock = out/'projection_clock.json'
        if not test_clock.exists():
            started = time.time()
            write_json(test_clock,{'started':started,'deadline':started+1800})
        test_status=run_workers(tests,{'output_guard_bytes':100_000_000},0,test_workers,read(test_clock)['deadline'])
        write_json(tests/'status.json',test_status)
    if read(tests/'status.json')['reason']!='completed' or not proof.exists():
        raise RuntimeError('the actual two-rank padding and projection check did not pass')
    receipt=read(proof)
    if receipt['world_size']!=2 or not any(row['anchor_before_projection'] for row in receipt['cases']):
        raise RuntimeError('projection receipt does not cover the required anchor case')

    def launch(phase, jobs, devices):
        wait_cards(phase,devices,[spec['minimum_free_mib'] for _,spec in jobs])
        running = []
        for (name,spec),card in zip(jobs,devices,strict=True):
            folder = out/name
            for sub in ('cache','private'):
                (folder/sub).mkdir(parents=True)
            write_json(folder/'protocol.json',spec)
            env = {**os.environ,'OUT':str(folder),'CUDA_VISIBLE_DEVICES':card,'MODULE':'clinical_pact.supervise_v3'}
            for k in ('HF_HOME','TMPDIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR'):
                env[k] = str(folder/'cache')
            with (folder/'launcher.log').open('x') as stream:
                process = subprocess.Popen(['python','-c',BOOTSTRAP],cwd=folder,env=env,
                            start_new_session=True,stdout=stream,stderr=subprocess.STDOUT)
            (folder/'launcher.pid').write_text(str(process.pid)+'\n')
            running.append((process,folder))
        mark(phase,state='running',runs=[folder.name for _,folder in running])
        for process,folder in running:
            code=process.wait()
            state=folder/'status.json'
            if code or not state.is_file() or read(state)['reason']!='completed':
                raise RuntimeError(f'{phase} did not complete for {folder.name}')
        return [folder for _,folder in running]

    mark('waiting_for_step0')
    clock = read(step0_run/'clock.json')
    while not (step0_run/'v31_step0_result.json').is_file():
        state = step0_run/'status.json'
        if state.exists() and read(state)['reason']!='completed':
            raise RuntimeError('Step 0 failed')
        pid = (step0_run/'launcher.pid').read_text().strip()
        if not Path(f'/proc/{pid}/cwd').exists():
            raise RuntimeError('Step 0 exited without a verified aggregate')
        if time.time()>=clock['deadline']:
            raise RuntimeError('Step 0 exceeded its original time limit')
        time.sleep(15)
    step0 = read(step0_run/'v31_step0_result.json')
    decision = step0['decision']
    arms = [a for a in step1['arms'] if a!='anchor' or decision['run_anchor']]
    ref = decision['reference']

    acceptance = [
        profile('s0',100,mode='v31',anchor=decision['run_anchor'],kl=not decision['run_anchor'],stage=2,smoke=True),
        profile('s1',100,mode='no_memory',anchor=False,kl=True,stage=2,smoke=True)
    ]
    receipts=launch('real_model_acceptance',acceptance,cards)
    first=receipts[0]
    memory=read(first/'s2'/'audit.json')['audits'][0]['tasks']['medbook']
    if memory['audit_only']['flips'] or memory['replay']['flips']:
        raise RuntimeError('step-zero memory partitions do not preserve their original decisions')
    if decision['run_anchor'] and ref=='stage_start' and read(first/'s2'/'blind_initial_audit.json')['audited_blind_kl']!=0.:
        raise RuntimeError('nonzero blind KL at the stage start')
    peaks = [max(max(r['peak_reserved_bytes']) for r in read(folder/'s2'/'timing.json'))/2**20 for folder in receipts]
    write_json(out/'acceptance.json',{'single_gpu_peak_mib':peaks,'memory_at_step_zero':memory,
                                       'projection_padding':receipt['fisher']['parameter_padding']})
    all_v31_mem=max(60000,int(peaks[0])+512)
    kl_mem=max(65000,int(peaks[1])+512)

    candidates = [profile('s2' if a=='anchor' else 's3',100,mode='no_memory',anchor=a=='anchor',kl=a=='kl',
                          stage=2,minimum_free_mib=all_v31_mem if a=='anchor' else kl_mem) for a in arms]
    jobs=launch('step1_training',candidates,cards[:len(candidates)])
    reports={a:step1_metrics(folder,step1) for a,folder in zip(arms,jobs,strict=True)}
    old=step0['tasks']['pathvqa']['gspo_pathvqa']
    route=step1_decision(reports,step1)
    write_json(out/'v31_step1_result.json',{'arms':reports,'matched_existing_gspo_binary':old,'route':route})
    if route=='stop':
        complete('step1_failed',route=route)
        return

    pairs={}
    uses_anchor=route=='anchor'
    uses_kl=route=='kl'
    if uses_kl and decision['run_anchor']:
        combined = profile('s4',100,mode='v31',anchor=False,kl=True,stage=2,smoke=True)
        folder = launch('main_combined_memory_check',[combined],cards[:1])[0]
        peak = max(max(r['peak_reserved_bytes']) for r in read(folder/'s2'/'timing.json'))/2**20
        all_v31_mem = max(all_v31_mem,int(peak)+512)
        write_json(out/'combined_memory_check.json',{'single_gpu_peak_mib':peak})
    for seed in main['seeds']:
        method = profile(f'm{seed}',seed,mode='v31',anchor=uses_anchor,kl=uses_kl,
                         minimum_free_mib=max(all_v31_mem,kl_mem) if uses_kl else all_v31_mem)
        baseline = root/main['zero_kl_retained_baseline_seed100']
        reused = not uses_kl and seed==100
        if reused:
            fitted=launch('step2_training',[method],cards[:1])[0]
        else:
            name=main['zero_kl_queued_baselines'].get(str(seed),f'b{seed}') if not uses_kl else f'b{seed}'
            control=profile(name,seed,mode='no_memory',anchor=False,kl=uses_kl,
                            minimum_free_mib=kl_mem if uses_kl else 60000)
            fitted,baseline=launch('step2_training',[method,control],cards)
        pairs[str(seed)]={'control':run_metrics(baseline,step0 if reused else None),
                          'method':run_metrics(fitted),'retention':paired_retention(baseline,fitted),
                          'shared_medbook_start':True}
        write_json(out/'v31_seed_results.json',pairs)
        if seed==main['first_seed']:
            gate=first_seed_gate(pairs[str(seed)],main)
            write_json(out/'v31_first_seed_gate.json',gate)
            if not gate['passed']:
                complete('step2_first_seed_failed',route=route)
                return
    gate=main_gate(pairs,main,uses_anchor)
    write_json(out/'v31_main_result.json',{'route':route,'pairs':pairs,'gate':gate})
    if not gate['passed']:
        complete('step2_failed',route=route)
        return

    outcome={'original_v3':run_metrics(root/main['historical_v3_semantic_rescore'],step0,'v3')}
    for idx,label in enumerate(main['ablation_order']):
        if label=='without_blind_anchor' and not uses_anchor:
            continue
        job=profile(f'a{idx}',main['ablation_seed'],mode='v31',anchor=uses_anchor and label!='without_blind_anchor',
                    kl=uses_kl,projection=label!='without_projection',
                    control_from_replay=label=='without_audit_controller',
                    minimum_free_mib=max(all_v31_mem,kl_mem) if uses_kl else all_v31_mem)
        folder=launch('step3_ablation',[job],cards[:1])[0]
        outcome[label]=run_metrics(folder)
        write_json(out/'v31_ablations_result.json',outcome)
    complete('step3_completed_step4_protocol_needed',route=route)


def main():
    out = Path(os.environ['OUT'])
    try:
        dispatch(out)
    except Exception as exc:
        write_json(out/'status.json',{'reason':'failure','type':type(exc).__name__,'message':str(exc)})
        raise


if __name__ == '__main__':
    main()
