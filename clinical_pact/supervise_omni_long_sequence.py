"""Serial single-card stages, fixed wall and storage budgets, and aggregate releases."""
import fcntl
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import time

from .omni_long_sequence import publishable_report, summarize_stage
from .omni_temperature import read
from .score_retained_checkpoints import write_json
from .supervise_semantic_replay import run_workers


def choose_card(cards, minimum, deadline, progress):
    while time.time() < deadline:
        sizes = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = {int(index): int(memory) for index, memory in (row.split(',') for row in sizes.splitlines())}
        eligible = [card for card in cards if free.get(card, 0) >= minimum]
        if eligible:
            return eligible[0]
        progress('waiting_for_memory', free_mib={card: free.get(card) for card in cards})
        time.sleep(20)
    raise TimeoutError('neither assigned card met the frozen memory threshold in time')


def timing(train_rows, phases, evaluation=None):
    result = {'updates': len(train_rows), 'train_seconds': sum(row['seconds'] for row in train_rows),
              'train_peak_allocated_mib': max((max(r['peak_allocated_bytes']) for r in train_rows), default=0) / 2**20,
              'train_peak_reserved_mib': max((max(r['peak_reserved_bytes']) for r in train_rows), default=0) / 2**20,
              'worker_seconds': sum(p['seconds'] for p in phases)}
    if evaluation:
        result.update(eval_seconds=evaluation['seconds'], eval_peak_reserved_mib=evaluation['peak_reserved_mib'])
    return result


def checkpoint_ready(path):
    index = path / 'model.safetensors.index.json'
    weights = set(read(index)['weight_map'].values()) if index.is_file() else {'model.safetensors'}
    return (path / 'config.json').is_file() and bool(weights) and all(
        (path / fn).is_file() and (path / fn).stat().st_size > 0 for fn in weights)


def run(out):
    cfg = read(out / 'protocol.json')
    if cfg['gpu_order'] != [5, 4]:
        raise ValueError('this sequence is restricted to GPUs 5 and 4')
    if not (out / 'registration.json').is_file():
        raise ValueError('the frozen split and rules must be pushed before any training')
    study = out.parent / cfg['source_study']
    temperature = out.parent / cfg['temperature_study']
    manifest = read(out.parent / cfg['temperature_split'])
    summaries, private_paths = {}, {}
    for i in range(3):
        arm = cfg['checkpoint_aliases'][f'L{i}']
        path = study / arm
        if read(path / 'status.json')['reason'] != 'completed':
            raise ValueError(f'prior endpoint {arm} is incomplete')
        evaluation = read(path / 'evaluation.json')
        private_paths[i] = path / 'private/predictions.json'
        summaries[i] = summarize_stage(cfg, i, evaluation, read(private_paths[i]),
            read(temperature / 'private' / f'{arm}.json'), manifest)
        rows = read(path / 'train/timing.json') if i else []
        summaries[i]['timing'] = timing(rows, read(path / 'status.json')['phases'], evaluation)

    clock = out / 'clock.json'
    if clock.exists():
        deadline = read(clock)['deadline']
    else:
        start = time.time()
        deadline = start + cfg['sequence_wall_seconds']
        with clock.open('x') as stream:
            json.dump({'started': start, 'deadline': deadline}, stream)
    resource.setrlimit(resource.RLIMIT_FSIZE, (10_000_000_000, 10_000_000_000))
    active = None

    def progress(state, **fields):
        write_json(out / 'progress.json', {'state': state, 'stage': active, 'completed': sorted(summaries),
                                           'updated_epoch': time.time(), **fields})

    def launch(location, stage, model, *, acceptance=False):
        task = cfg['stages'][stage-1]
        stream = cfg['data_verification']['streams'][task]
        updates = cfg['preflight_updates'] if acceptance else stream['updates']
        attempts = []
        phases = []
        limit = None
        for n in range(2):
            card = choose_card(cfg['gpu_order'], cfg['minimum_free_mib'], limit or deadline, progress)
            if limit is None:
                now = time.time()
                limit = min(now + cfg['max_wall_seconds'], deadline)
            run_dir = location / f'a{n+1}'
            run_dir.mkdir(mode=0o700, parents=True)
            (run_dir / 'private').mkdir(mode=0o700)
            (run_dir / 'cache').mkdir(mode=0o700)
            trial = {'id': f'L{stage}', 'task': task, 'start': str(model), 'checkpoint': str(model),
                     'beta': cfg['training']['beta'], 'seed': cfg['seed'], 'updates': updates,
                     'train_questions': stream['selected_rows'], 'acceptance': acceptance, 'memory': False,
                     'save_legal_logits': True, 'greedy_tasks': [task]}
            write_json(run_dir / 'trial.json', trial)
            write_json(run_dir / 'clock.json', {'started': time.time(), 'deadline': limit})
            local = {'MODULE': 'clinical_pact.omni_trial', 'OUT': str(run_dir), 'STUDY_OUT': str(out),
                     'CUDA_VISIBLE_DEVICES': str(card), 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}
            for key in ('HF_HOME', 'TMPDIR', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR',
                        'XDG_CACHE_HOME', 'CUDA_CACHE_PATH'):
                local[key] = str(run_dir / 'cache')
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = str(sock.getsockname()[1])
            train = {**local, 'PHASE': 'train', 'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '1',
                     'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': port}
            progress('acceptance' if acceptance else 'training', gpu=card, task=task,
                     attempt=n+1, updates=updates)
            result = run_workers(run_dir, cfg, 0, [train], limit, storage_root=out)
            phases.append(result)
            attempts.append({**result, 'action': 'training', 'attempt': n+1, 'gpu': card})
            if result['reason']=='completed':
                if not acceptance and not checkpoint_ready(run_dir / 'model'):
                    raise RuntimeError('completed training did not save a usable checkpoint')
                break
            write_json(location / 'attempts.json', attempts)
            if result['reason'] != 'worker_failure':
                raise RuntimeError(f'training failed: {result["reason"]}')
        else:
            raise RuntimeError('stage failed twice; all training attempt logs retained')
        rows = read(run_dir / 'train/timing.json')
        if len(rows) != updates or read(run_dir / 'training.json')['updates'] != updates:
            raise ValueError('the worker did not complete the frozen update count')
        if acceptance:
            metrics = {**timing(rows, phases), 'seconds_per_update': [r['seconds'] for r in rows],
                       'gpu': card, 'attempts': attempts, 'task': task}
            write_json(location / 'acceptance.json', metrics)
            return metrics

        trial['checkpoint'] = str(run_dir / 'model')
        write_json(run_dir / 'trial.json', trial)
        for evaluation_try in range(2):
            if evaluation_try:
                card = choose_card(cfg['gpu_order'], cfg['minimum_free_mib'], limit, progress)
                local['CUDA_VISIBLE_DEVICES'] = str(card)
            progress('evaluating', gpu=card, task=task, attempt=evaluation_try+1)
            result = run_workers(run_dir, cfg, 1+evaluation_try, [{**local, 'PHASE': 'evaluate'}],
                                 limit, storage_root=out)
            phases.append(result)
            attempts.append({**result, 'action': 'evaluation', 'attempt': evaluation_try+1, 'gpu': card})
            write_json(location / 'attempts.json', attempts)
            if result['reason'] == 'completed':
                break
            if result['reason'] != 'worker_failure':
                raise RuntimeError(f'evaluation failed: {result["reason"]}')
        else:
            raise RuntimeError('evaluation failed twice; trained checkpoint retained')
        evaluation = read(run_dir / 'evaluation.json')
        private_paths[stage] = run_dir / 'private/predictions.json'
        preds = read(private_paths[stage])
        logits = {k: [r['logits'] for r in v['real']] for k, v in preds.items()}
        summaries[stage] = {**summarize_stage(cfg, stage, evaluation, preds, logits, manifest),
                            'timing': timing(rows, phases, evaluation), 'attempts': attempts}
        write_json(location / 'summary.json', summaries[stage])
        return run_dir / 'model'

    def release(name, *, final=False):
        directory = out / 'public' / name
        directory.mkdir(mode=0o700)
        publishable_report(directory, cfg, summaries, manifest, private_paths, final=False)
        if final:
            publishable_report(directory, cfg, summaries, manifest, private_paths, final=True)
        write_json(directory / 'ready.json', {'stage': name, 'final': final})

    model = out.parent / cfg['start_checkpoint']
    if not checkpoint_ready(model):
        raise ValueError('the E3 endpoint checkpoint is unavailable')
    active = 'acceptance'
    report = launch(out / 'check', 3, model, acceptance=True)
    setup_receipt = out / 'initial_setup/attempts.json'
    if setup_receipt.exists():
        report['interpreter_setup_failures'] = read(setup_receipt)
    directory = out / 'public' / 'acceptance'
    directory.mkdir(mode=0o700, parents=True)
    write_json(directory / 'omni_long_sequence_acceptance.json', report)
    write_json(directory / 'ready.json', {'stage': 'acceptance'})
    progress('waiting_for_acceptance_publication')
    while not (out / 'acceptance_published.json').is_file():
        if time.time() >= deadline:
            raise TimeoutError('acceptance report was not published within the run budget')
        time.sleep(5)
    for stage in range(3, len(cfg['stages'])+1):
        active = f'L{stage}'
        model = launch(out / active, stage, model)
        release(active, final=stage == len(cfg['stages']))
        progress('stage_complete')
    progress('finished')


def main():
    out = Path(os.environ['OUT'])
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(out)
        except Exception as exc:
            write_json(out / 'failure.json', {'type': type(exc).__name__, 'message': str(exc)})
            raise


if __name__ == '__main__':
    main()
