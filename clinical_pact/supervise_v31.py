"""Resume the preregistered v3.1 gates on GPU 5, with matched dual-card fallback."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time

from .score_retained_checkpoints import write_json
from .supervise_semantic_replay import BOOTSTRAP
from .v31_metrics import (apply_image_dependence, controller_probe, first_seed_gate, main_gate,
                          paired_retention, read, run_metrics, step1_decision, step1_metrics,
                          write_step1_report)


def memory_cards(cards, required):
    output = subprocess.check_output(['nvidia-smi','-i',','.join(cards),
               '--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    free = {gpu.strip():int(mib) for gpu,mib in (line.split(',') for line in output.splitlines())}
    return all(free.get(card,0)>=needed for card,needed in zip(cards,required,strict=True))


class TrialFailure(RuntimeError):
    def __init__(self, phase, folder):
        super().__init__(f'{phase} did not complete for {folder.name}')
        self.folder = folder

    def is_oom(self):
        return any('out of memory' in p.read_text(errors='replace').lower() for p in self.folder.glob('p*_w*.log'))


def dispatch(out):
    root = Path(os.environ['ROOT'])
    step0_run = Path(os.environ['V31_STEP0_OUT'])
    step1 = read(out/'v31_step1_protocol.json')
    main = read(out/'v31_main_protocol.json')
    overnight = read(out/'v31_overnight_protocol.json')
    registration = read(out/'registration.json')
    previous = Path(os.environ['V31_RESUME_RUN']) if os.environ.get('V31_RESUME_RUN') else None
    papo_source = Path(os.environ['V31_PAPO_OOM_RUN']) if os.environ.get('V31_PAPO_OOM_RUN') else None
    anchor_source = Path(os.environ['V31_ACTIVE_ANCHOR']) if os.environ.get('V31_ACTIVE_ANCHOR') else None
    amendment = read(out/'v31_amendment_after_overnight.json') if anchor_source else None
    historical_conflict = None
    if amendment:
        evidence=read(out/'amendment_registration.json')
        if evidence['anchor_endpoint_at_verification'] or evidence['papo_endpoint_at_verification']:
            raise ValueError('endpoint already existed at amendment publication')
        frozen_at=datetime.fromisoformat(evidence['publicly_verified_at']).timestamp()
        historical_conflict=read(out/'prior_conflict_reference_result.json')
        if not (out/'private'/'prior_conflict_protocol.json').is_file():
            raise ValueError('the common prior-conflict protocol must be present before dispatch')
    cards = os.environ['GPU_ASSIGNMENT'].split(',')
    if cards != overnight['gpu_order'] or cards != ['5','4']:
        raise ValueError('this queue is authorized only on GPU 5, with GPU 4 for dual-card fallback')
    registered = datetime.fromisoformat(registration['publicly_verified_at'])
    cutoff = datetime.fromisoformat(overnight['registration_cutoff_asia_shanghai'])
    timely = registered < cutoff and registration['no_original_step1_result_at_publication']
    projection = read(Path(os.environ['V31_PROJECTION_RECEIPT']))
    if projection['world_size']!=2 or not any(row['anchor_before_projection']
                 and row['max_abs_error']==0 for row in projection['cases']):
        raise ValueError('require the verified padded two-rank projection receipt')

    def mark(phase, **values):
        write_json(out/'progress.json',{'phase':phase,**values})

    def complete(outcome, **values):
        result = {'reason':'completed','outcome':outcome,**values}
        write_json(out/'status.json',result)
        mark('completed',outcome=outcome)

    mark('waiting_for_step0')
    while not (step0_run/'v31_step0_result.json').is_file():
        state = step0_run/'status.json'
        if state.exists() and read(state)['reason']!='completed':
            raise RuntimeError('Step 0 failed')
        pid = (step0_run/'launcher.pid').read_text().strip()
        if not Path(f'/proc/{pid}/cwd').exists():
            raise RuntimeError('Step 0 exited without a verified aggregate')
        if time.time()>=read(step0_run/'clock.json')['deadline']:
            raise RuntimeError('Step 0 exceeded its original time limit')
        time.sleep(15)
    step0 = read(step0_run/'v31_step0_result.json')
    decision = step0['decision']
    arms = [a for a in step1['arms'] if a!='anchor' or decision['run_anchor']]
    if timely:
        arms.append('papo')
    ref = decision['reference']

    def profile(seed, *, mode, arm='none', dual=False, stage=3, smoke=False, **options):
        kl=arm=='kl'
        spec = {**main,'seed':seed,'mode':mode,'stop_stage':stage,'v31':True,'single_gpu':not dual,
                'r1_beta':step1['kl_beta'] if kl else 0.,'enable_blind_anchor':arm=='anchor',
                'blind_reference':ref,'papo':overnight['papo'] if arm=='papo' else None,
                'minimum_free_mib':47000 if dual else (65000 if kl or arm=='papo' else 60000),
                'v31_disable_trace_cache':arm in ('anchor','papo'),
                **options}
        if smoke:
            spec.update(updates=step1['acceptance_steps'],v31_acceptance=True,
                        max_wall_seconds=3600,output_guard_bytes=2_000_000_000)
        if arm=='papo':
            spec['cuda_allocator']='expandable_segments:True'
            spec['release_unused_cuda_cache']=True
        if amendment and stage==3 and not options.get('controller_historical_run'):
            spec['prior_conflict_manifest']=str(out/'private'/'prior_conflict_protocol.json')
            if mode=='v31':
                spec['binary_memory_balance']=amendment['step2']['memory_balance']
        return spec

    def launch(phase, name, spec):
        devices=cards[:1] if spec['single_gpu'] else cards
        needed=[spec['minimum_free_mib']]*len(devices)
        waiting_until=time.time()+4*3600
        while not memory_cards(devices,needed):
            mark(phase,state='waiting_for_memory',run=name,cards=devices,minimum_free_mib=needed)
            if time.time()>=waiting_until:
                raise RuntimeError(f'{phase} could not acquire the required memory')
            time.sleep(30)
        folder=out/name
        for sub in ('cache','private'):
            (folder/sub).mkdir(parents=True)
        write_json(folder/'protocol.json',spec)
        env={**os.environ,'OUT':str(folder),'CUDA_VISIBLE_DEVICES':','.join(devices),
             'MODULE':'clinical_pact.supervise_v3'}
        if spec.get('cuda_allocator'):
            env['PYTORCH_CUDA_ALLOC_CONF']=spec['cuda_allocator']
        for key in ('HF_HOME','TMPDIR','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR'):
            env[key]=str(folder/'cache')
        with (folder/'launcher.log').open('x') as stream:
            process=subprocess.Popen(['python','-c',BOOTSTRAP],cwd=folder,env=env,
                      start_new_session=True,stdout=stream,stderr=subprocess.STDOUT)
        (folder/'launcher.pid').write_text(str(process.pid)+'\n')
        mark(phase,state='running',run=name,cards=devices)
        code=process.wait()
        state=folder/'status.json'
        if code or not state.is_file() or read(state)['reason']!='completed':
            raise TrialFailure(phase,folder)
        return folder

    def acceptance(dual):
        prefix='d' if dual else 's'
        measured={}
        checks=[('kl','no_memory'),('anchor' if decision['run_anchor'] else 'none','v31')]
        if timely:
            checks.append(('papo','no_memory'))
        for index,(arm,mode) in enumerate(checks):
            spec=profile(100,mode=mode,arm=arm,dual=dual,stage=2,smoke=True,record_yes_audit=True)
            if dual and (out/f's{index}'/'clock.json').is_file():
                spec['original_clock']=f's{index}/clock.json'
            run=launch('real_model_acceptance',f'{prefix}{index}',spec)
            rows=read(run/'s2'/'timing.json')
            if len(rows)!=step1['acceptance_steps']:
                raise RuntimeError('the optimizer acceptance did not complete three steps')
            measured[arm]={'peak_reserved_mib':max(max(r['peak_reserved_bytes']) for r in rows)/2**20,
                           'step_seconds':[r['seconds'] for r in rows]}
            if mode=='v31':
                checks_at_zero=read(run/'s2'/'audit.json')['audits'][0]['tasks']['medbook']
                for key in ('audit_only','replay'):
                    if checks_at_zero[key]['flips']:
                        raise RuntimeError('the step-zero memory audit did not reproduce the boundary')
                if arm=='anchor':
                    audit=read(run/'s2'/'blind_initial_audit.json')
                    if ref=='stage_start' and audit['audited_blind_kl']!=0.:
                        raise RuntimeError('nonzero blind KL at the stage start')
                    measured[arm]['blind_initial_audit']=audit
        return measured

    def run_controller():
        probe=overnight['control_probe']
        historical=root/probe['historical_run']
        try:
            trial=launch('controller_probe','c0',profile(probe['seed'],mode='v31',start_stage=3,
                  controller_historical_run=str(historical),stage3_checkpoint=str(historical/'s2'/'model')))
            controller_probe(out,trial,root/probe['historical_semantic_evaluation'],step0,probe)
        except (RuntimeError,ValueError,OSError) as error:
            write_json(out/'controller_probe_failure.json',{'type':type(error).__name__,'message':str(error)})

    def collect_anchor():
        clock=read(anchor_source/'clock.json')
        mark('waiting_for_active_anchor',state='running',cards=cards[:1])
        status=anchor_source/'status.json'
        pid=(anchor_source/'launcher.pid').read_text().strip()
        while not status.exists():
            if time.time()>=clock['deadline'] or not Path(f'/proc/{pid}/cwd').exists():
                raise RuntimeError('the carried-over anchor did not reach its endpoint')
            time.sleep(15)
        if read(status)['reason']!='completed':
            raise TrialFailure('carried-over anchor',anchor_source)
        endpoint=anchor_source/'e2'/'aggregate.json'
        if endpoint.stat().st_mtime<=frozen_at:
            raise ValueError('the carried-over endpoint predates the verified amendment')
        return anchor_source

    try:
        if previous:
            recorded = read(previous/'v31_step1_partial.json')
            if (set(recorded)!={'kl'} or read(previous/'t0'/'status.json')['reason']!='completed'
                    or not (previous/'v31_controller_probe_result.json').is_file()
                    or read(previous/'t1'/'status.json')['reason']!='worker_failure'
                    or not any('tracing error at step' in p.read_text(errors='replace')
                               for p in (previous/'t1').glob('p*_w*.log'))):
                raise ValueError('expected completed KL and controller results plus an anchor trace failure')
            receipt = read(previous/'acceptance.json')
            dual = len(receipt['cards'])==2
            measured = receipt['measurements']
            reports = recorded
            carried = {'prior_run':previous.name,'completed':['step0','kl','controller_probe'],
                       'retry':'anchor_trace_failure'}
            if papo_source:
                failed=papo_source/'t2'
                reports=read(papo_source/'v31_step1_partial.json')
                if (not amendment or dual or set(reports)!={'kl','anchor'} or reports['kl']!=recorded['kl']
                        or 'image_dependence' not in reports['anchor']['checks']
                        or read(failed/'status.json')['reason']!='worker_failure'
                        or not TrialFailure('PAPO first attempt',failed).is_oom()
                        or (failed/'s2'/'model').exists()):
                    raise ValueError('expected preserved Step 1 results and a failed PAPO run without a checkpoint')
                carried.update(prior_run=papo_source.name,retry='papo_single_gpu_oom')
                carried['completed'].append('anchor')
            write_json(out/'reused_results.json',carried)
            write_json(out/'v31_step1_partial.json',reports)
        else:
            dual=False
            try:
                measured=acceptance(dual)
            except TrialFailure as error:
                if not error.is_oom():
                    raise
                write_json(out/'dual_fallback.json',{'reason':'verified_single_gpu_out_of_memory','trial':error.folder.name})
                dual=True
                measured=acceptance(dual)
            reports={}
        write_json(out/'acceptance.json',{'cards':cards if dual else cards[:1],'measurements':measured})

        def reserve(spec, key):
            if key in measured:
                peak=int(measured[key]['peak_reserved_mib'])
                spec['minimum_free_mib']=max(spec['minimum_free_mib'],peak+384)
            return spec

        for index,arm in enumerate(arms):
            if arm in reports:
                continue
            spec=reserve(profile(100,mode='no_memory',arm=arm,dual=dual,stage=2,record_yes_audit=True),arm)
            if previous and arm=='anchor':
                spec['original_clock']=str(previous/'t1'/'clock.json')
            if papo_source and arm=='papo':
                spec['original_clock']=str(papo_source/'t2'/'clock.json')
                spec['minimum_free_mib']=70000
            folder=collect_anchor() if arm=='anchor' and anchor_source else launch('step1_training',f't{index}',spec)
            reports[arm]=apply_image_dependence(arm,step1_metrics(folder,step1),amendment['step1'] if amendment else None)
            audit_rows=[json.loads(line) for line in (folder/'s2'/'audit.jsonl').read_text().splitlines()]
            reports[arm]['yes_audits']=[{'step':r['step'],**audit} for r in audit_rows
                if (audit:=r.get('yes_audit') or
                   (r['blind'] if r.get('blind') and 'real_yes_fraction' in r['blind'] else None))]
            if arm=='papo':
                reports[arm]['papo_updates']=[{'step':r['step'],**r['papo']} for r in audit_rows if r.get('papo')]
            write_json(out/'v31_step1_partial.json',reports)
        route=step1_decision(reports,step1,overnight if timely else None)
        report={'arms':reports,'route':route,'matched_existing_gspo_binary':step0['tasks']['pathvqa']['gspo_pathvqa'],
                'amendment_eligible':timely,'excluded_arms':sorted(set(['kl','anchor','papo'])-set(arms)),
                'cards':cards if dual else cards[:1],'papo_step4_baseline':route!='papo',
                'r1_beta':step1['kl_beta'] if route=='kl' else 0.,'module_b':route if route in ('papo','anchor') else None}
        if amendment:
            report['after_overnight_amendment']={'commit':evidence['commit'],'step1':amendment['step1']}
        write_json(out/'v31_step1_result.json',report)
        write_step1_report(out,report)
    finally:
        if previous is None:
            run_controller()

    if route=='stop':
        complete('step1_failed',route=route)
        return

    uses_kl=route=='kl'
    module_b=route in ('anchor','papo')
    if route in ('kl','papo'):
        try:
            proof=launch('main_combined_memory_check','c1',profile(100,mode='v31',arm=route,dual=dual,stage=2,smoke=True))
        except TrialFailure as error:
            if dual or not error.is_oom():
                raise
            dual=True
            spec=profile(100,mode='v31',arm=route,dual=True,stage=2,smoke=True,original_clock='c1/clock.json')
            proof=launch('main_combined_memory_check','c2',spec)
        rows=read(proof/'s2'/'timing.json')
        measured['combined']={'peak_reserved_mib':max(max(r['peak_reserved_bytes']) for r in rows)/2**20,
                              'step_seconds':[r['seconds'] for r in rows]}
        write_json(out/'combined_memory_check.json',measured['combined'])
    pairs={}
    for seed in main['seeds']:
        method=reserve(profile(seed,mode='v31',arm=route,dual=dual),'combined' if route!='anchor' else 'anchor')
        fitted=launch('step2_training',f'm{seed}',method)
        reused=not uses_kl and not dual and seed==100
        baseline=root/main['zero_kl_retained_baseline_seed100']
        if not reused:
            name=main['zero_kl_queued_baselines'].get(str(seed),f'b{seed}') if not uses_kl and not dual else f'b{seed}'
            control=reserve(profile(seed,mode='no_memory',arm='kl' if uses_kl else 'none',dual=dual),
                            'kl' if uses_kl else 'none')
            baseline=launch('step2_training',name,control)
        pairs[str(seed)]={'control':run_metrics(baseline,step0 if reused else None,prior_conflict=historical_conflict),
                          'method':run_metrics(fitted),'retention':paired_retention(baseline,fitted),
                          'shared_medbook_start':True}
        write_json(out/'v31_seed_results.json',pairs)
        if seed==main['first_seed']:
            gate=first_seed_gate(pairs[str(seed)],main)
            write_json(out/'v31_first_seed_gate.json',gate)
            if not gate['passed']:
                complete('step2_first_seed_failed',route=route)
                return
    gate=main_gate(pairs,main,module_b)
    write_json(out/'v31_main_result.json',{'route':route,'pairs':pairs,'gate':gate})
    if not gate['passed']:
        complete('step2_failed',route=route)
        return

    outcome={'original_v3':run_metrics(root/main['historical_v3_semantic_rescore'],step0,'v3',historical_conflict)}
    for index,label in enumerate(main['ablation_order']):
        if label=='without_blind_anchor' and not module_b:
            continue
        arm='none' if label=='without_blind_anchor' else route
        spec=profile(main['ablation_seed'],mode='v31',arm=arm,dual=dual,projection=label!='without_projection',
                    control_from_replay=label=='without_audit_controller')
        folder=launch('step3_ablation',f'a{index}',spec)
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


if __name__=='__main__':
    main()
