"""A matched sequential/reset TTRL pilot with image-disjoint evaluation."""
import fcntl
import json
import os
from pathlib import Path
import random
import resource
import socket
import time

import numpy as np

from .choices import choice_view_k, letter_tokens
from .decision_diagnostic import choose, summarize
from .probe import input_for, sample_answers
from .redact_train import redact_records
from .replication import image_paired_interval, reserve_groups
from .tt_data import load_labeled_eval, load_unlabeled
from ..omni_temperature import read
from ..score_retained_checkpoints import write_json
from ..supervise_omni_long_sequence import checkpoint_ready, choose_card
from ..supervise_semantic_replay import run_workers


def prepare(out, cfg):
    private = out / 'private'
    private.mkdir(mode=0o700)
    paths = {task: Path(os.environ['TT_DATA']) / f'MedicalVQA_{task}' for task in cfg['tasks']}
    splits = {task: {split: read(folder / f'jsons/{split}/data.json') for split in ('train', 'validation', 'test')}
              for task, folder in paths.items()}
    roots = {task: (folder / 'images').resolve(strict=True) for task, folder in paths.items()}
    previous_fundus = set()
    for name in ('run20', 'run22'):
        with (out.parent / name / 'votes.jsonl').open() as stream:
            previous_fundus.update(q['id'] for line in stream for q in json.loads(line)['questions'])

    historical_images = set()
    for task, parts in splits.items():
        historical_images.update(roots[task] / row['image'] for split in ('validation', 'test') for row in parts[split])
        used = read(out.parent / 'run36/private' / f'train_{task}.json')
        historical_images.update(Path(row['image']) for row in used)
        if task == 'Fundus':
            historical_images.update(roots[task] / row['image'] for row in parts['train']
                                     if str(row['id']) in previous_fundus)
    historical_images = {path.resolve(strict=True) for path in historical_images}

    frozen, held_paths = {}, set()
    for i, task in enumerate(cfg['tasks']):
        rows = splits[task]['train']
        root = roots[task]
        shadow = [r for r in rows if (root / r['image']).resolve() not in historical_images | held_paths]
        ids, _, _, _ = reserve_groups(shadow, root, cfg['holdout_min_questions'], cfg['split_seed'] + i)
        cohort = load_labeled_eval(paths[task], 'train', include_ids=ids)
        images = {item.image for item, _ in cohort}
        if images & (historical_images | held_paths):
            raise ValueError('overlap in the fresh evaluation images')
        held_paths.update(images)
        frozen[task] = ids

    streams = {}
    for task, ids in frozen.items():
        root = roots[task]
        rows = splits[task]['train']
        available = [row for row in rows if (root / row['image']).resolve() not in held_paths]
        random.Random(cfg['seed']).shuffle(available)
        selected = available[:cfg['train_questions']]
        if len(selected) != cfg['train_questions']:
            raise ValueError('insufficient adaptation examples')
        target = private / task
        redact_records(paths[task], target, selected, cfg['seed'])
        stream = load_unlabeled(target, 'train', cfg['seed'])
        if {item.image for item in stream} & held_paths:
            raise ValueError('adaptation images overlap an evaluation cohort')
        write_json(private / f'{task}_holdout.json', sorted(ids))
        write_json(private / f'{task}_stream_ids.json', [item.id for item in stream])
        streams[task] = {'adaptation_questions': len(stream), 'holdout_questions': len(ids),
                         'holdout_images': len({(root / r['image']).resolve() for r in rows if str(r['id']) in ids}),
                         'excluded_heldout_image_rows': len(rows) - len(available),
                         'historical_evaluation_and_stream_image_overlap': 0, 'adaptation_evaluation_image_overlap': 0}
    write_json(out / 'split_summary.json', streams)


def cohorts(out, cfg):
    root = Path(os.environ['TT_DATA'])
    for task in cfg['tasks']:
        ids = set(read(out / 'private' / f'{task}_holdout.json'))
        rows = load_labeled_eval(root / f'MedicalVQA_{task}', 'train', include_ids=ids)
        yield task, sorted(rows, key=lambda row: row[0].id)


def evaluate(out, cfg, pilot):
    import torch
    from ..validate_development import load_checkpoint

    stage = Path(os.environ['Q_STAGE'])
    model, processor = load_checkpoint(os.environ['TT_CHECKPOINT'], 0, cfg['seed'])
    scoring = cfg['legal_choice']
    prefix = scoring['assistant_prefix']
    prompt = scoring['prompt']
    tokens = {s: letter_tokens(processor.tokenizer, s, prefix) for s in ('AB', 'ABC', 'ABCD')}
    count = 0
    started = time.monotonic()
    all_predictions = {}
    with torch.inference_mode():
        for j, (task, items) in enumerate(cohorts(out, cfg)):
            cells = {}
            for i, (item, label) in enumerate(items):
                offset = 1 + (i + cfg['seed']) % (len(item.letters)-1)
                rotated, remap = choice_view_k(item, offset)
                row = {'id': item.id}
                for view, x, gold in [('real', item, label), ('black', item, label),
                                       ('rotated', rotated, remap[item.letters.index(label)])]:
                    pred, confidence = choose(model, processor, x, prompt, prefix, *tokens[x.letters], view == 'black')
                    row[view] = {'correct': pred == gold, 'letter': pred, 'confidence': confidence}
                if os.environ.get('Q_MAJ') == '1':
                    sampled = sample_answers(model, processor.tokenizer, input_for(processor, item, prompt),
                                             item.letters, label, pilot, cfg['seed']+10_000*j+i)
                    row['maj16'] = bool(sampled['maj16'])
                cells[item.id] = row
                count += 1
                if (i+1) % 25 == 0 or i+1 == len(items):
                    write_json(stage / 'evaluation_progress.json', {'task': task, 'done': i+1, 'total': len(items),
                               'seconds': time.monotonic()-started})
            all_predictions[task] = list(cells.values())
    write_json(stage / 'predictions.json', all_predictions)
    write_json(stage / 'evaluation.json', {'questions': count, 'seconds': time.monotonic()-started,
               'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20})


def analyze(out, cfg, names):
    predictions = {name: read(out / name / 'predictions.json') for name in names}
    result = {'split': read(out / 'split_summary.json'), 'checkpoints': {}, 'paired': {}}
    references = dict(cohorts(out, cfg))
    for name, modalities in predictions.items():
        result['checkpoints'][name] = {'tasks': {}}
        for task, records in modalities.items():
            if [row['id'] for row in records] != [item.id for item, _ in references[task]]:
                raise ValueError('checkpoint predictions do not match the frozen cohort')
            metrics = {view: summarize([row[view] for row in records], cfg['legal_choice'])
                       for view in ('real', 'black', 'rotated')}
            if name == 'frozen':
                metrics['maj16_accuracy'] = sum(row['maj16'] for row in records)/len(records)
            result['checkpoints'][name]['tasks'][task] = metrics
        result['checkpoints'][name]['evaluation'] = read(out / name / 'evaluation.json')

    def pair(label, task, after, before, reference='choice'):
        images = [str(item.image) for item, _ in references[task]]
        a, b = (predictions[n][task] for n in (after, before))
        delta = {view: np.array([int(x[view]['correct'])-int(y[view]['correct'])
                                 for x, y in zip(a, b, strict=True)]) for view in ('real', 'black', 'rotated')}
        if reference == 'maj16':
            delta = {'real_vs_maj16': [int(x['real']['correct'])-int(y['maj16']) for x, y in zip(a, b, strict=True)]}
        else:
            delta['real_minus_black_change'] = delta['real'] - delta['black']
        result['paired'][label] = {view: image_paired_interval(change, images, cfg) for view, change in delta.items()}

    if 'xray' in predictions:
        pair('xray_acquisition', 'XRay', 'xray', 'frozen')
        pair('xray_vs_frozen_maj16', 'XRay', 'xray', 'frozen', 'maj16')
        g = result['paired']['xray_acquisition']['real']
        result['gain_detected'] = g['estimate'] >= cfg['gain_minimum']-1e-12 and g['ci95'][0] > 0
    if 'sequential' in predictions:
        pair('xray_change_after_fundus', 'XRay', 'sequential', 'xray')
        pair('xray_retained_gain', 'XRay', 'sequential', 'frozen')
        pair('fundus_sequential_acquisition', 'Fundus', 'sequential', 'xray')
        g = result['paired']['xray_acquisition']['real']['estimate']
        retained = result['paired']['xray_retained_gain']['real']['estimate']
        result['xray_gain_fraction_retained'] = retained/g if result['gain_detected'] else None
        drop = result['paired']['xray_change_after_fundus']['real']
        result['learned_then_forgot'] = (result['gain_detected']
                                         and drop['estimate'] <= -cfg['retention_drop_minimum']+1e-12
                                         and drop['ci95'][1] < 0)
    if 'reset' in predictions:
        pair('fundus_reset_acquisition', 'Fundus', 'reset', 'frozen')
        pair('fundus_sequential_vs_reset', 'Fundus', 'sequential', 'reset')
        pair('xray_base_ability_after_fundus_reset', 'XRay', 'reset', 'frozen')
    return result


def report(out, result, final=False):
    label = {'frozen': 'Frozen 强制选择', 'xray': 'XRay 适应后（两臂共用）',
             'sequential': 'XRay → Fundus 顺序继承', 'reset': 'Fundus 从基座重启'}
    lines = ['# XRay → Fundus 无标签测试时适应试点', '',
             '每个阶段在新的按图像路径隔离的留出题上评分。XRay 的共用终点属于顺序组和重启组。',
             '', '| 检查点 | XRay 真实 / 黑图 / 置换 | Fundus 真实 / 黑图 / 置换 |',
             '|---|---:|---:|']
    for name, row in result['checkpoints'].items():
        values = [' / '.join(f'{row["tasks"][task][v]["accuracy"]:.2%}' for v in ('real','black','rotated'))
                  for task in ('XRay','Fundus')]
        lines.append(f'| {label[name]} | {values[0]} | {values[1]} |')
        if name == 'frozen':
            values = [f'{row["tasks"][task]["maj16_accuracy"]:.2%} / — / —' for task in ('XRay','Fundus')]
            lines.append(f'| Frozen + Maj@16 | {values[0]} | {values[1]} |')
    lines.extend(['', '## 配对变化', '', '| 比较 | 真实图 | 黑图 | 选项置换 | 真实减黑图 |',
                  '|---|---:|---:|---:|---:|'])
    comparison = {'xray_acquisition': 'XRay 适应后相对 Frozen',
                  'xray_vs_frozen_maj16': 'XRay 适应后相对 Frozen + Maj@16',
                  'xray_change_after_fundus': '学完 Fundus 后 XRay 的变化',
                  'xray_retained_gain': '终点 XRay 相对 Frozen 的剩余增益',
                  'fundus_sequential_acquisition': '顺序组在 Fundus 阶段的增益',
                  'fundus_reset_acquisition': '重启组在 Fundus 上的增益',
                  'fundus_sequential_vs_reset': 'Fundus 顺序组相对重启组',
                  'xray_base_ability_after_fundus_reset': '单练 Fundus 对基座 XRay 表现的影响'}
    for name, effects in result['paired'].items():
        cells = []
        for view in ('real', 'black', 'rotated', 'real_minus_black_change'):
            p = effects.get(view) or (effects.get('real_vs_maj16') if view == 'real' else None)
            cells.append(f'{p["estimate"]*100:+.2f} [{p["ci95"][0]*100:+.2f}, {p["ci95"][1]*100:+.2f}]' if p else '—')
        lines.append(f'| {comparison[name]} | ' + ' | '.join(cells) + ' |')
    lines.extend(['', '差值以百分点计。括号内为按图像分组的 95% 配对自助区间。黑图与选项置换用于解释收益。',
                  '', 'XRay 真实图增益' + ('达到' if result.get('gain_detected', False) else '未达到')
                  + '预先规定的探索门槛。'])
    if final:
        retained = result['xray_gain_fraction_retained']
        if retained is not None:
            lines.append(f'XRay 适应所得增益在 Fundus 更新后保留了 {retained:.1%}。')
            lines.append('先学后忘的探索门槛' + ('达到。' if result['learned_then_forgot'] else '未达到。'))
        else:
            lines.append('XRay 第一阶段的增益未达门槛，因此保留比例缺乏稳定的分母。')
    stem = 'RESULT' if final else 'XRAY'
    write_json(out / f'continuous_pilot_{stem.lower()}.json', result)
    path = out / f'CONTINUOUS_PILOT_{stem}_ZH.md'
    temp = path.with_suffix('.tmp')
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(path)


def run(out, cfg, pilot):
    if cfg['tasks'] != ['XRay','Fundus'] or cfg['gpu_order'] != [5,4]:
        raise ValueError('unexpected task sequence or GPU assignment')
    started = time.time()
    deadline = started + cfg['max_wall_seconds']
    with (out / 'clock.json').open('x') as stream:
        json.dump({'started': started, 'deadline': deadline}, stream)
    resource.setrlimit(resource.RLIMIT_FSIZE, (10_000_000_000, 10_000_000_000))
    if not (out / 'split_summary.json').exists():
        prepare(out, cfg)
    base = Path(os.environ['ROOT']) / 'models/base'
    phases = []

    def launch(name, module, minimum, location, settings):
        def progress(state, **fields):
            write_json(out / 'progress.json', {'phase': name, 'state': state, **fields})
        gpu = choose_card(cfg['gpu_order'], minimum, deadline, progress)
        env = {'MODULE': module, 'CUDA_VISIBLE_DEVICES': str(gpu), 'TORCHINDUCTOR_COMPILE_THREADS':'1',
               'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True', **settings}
        progress('running', gpu=gpu)
        receipt = run_workers(location, cfg, len(phases), [env], deadline, storage_root=out)
        phases.append({'name': name, 'gpu': gpu, **receipt})
        write_json(out / 'phases.json', phases)
        if receipt['reason'] != 'completed':
            raise RuntimeError(f'{name}: {receipt["reason"]}')

    def train(name, task, checkpoint, smoke=False):
        stage = out / name
        stage.mkdir(mode=0o700)
        settings = {**pilot, 'task': task, 'gpu_count': 1,
                    'features': {**pilot['features'], 'updates': cfg['updates']}}
        if smoke:
            settings['acceptance_updates'] = cfg['acceptance_updates']
        assert settings['features']['updates'] * settings['features']['prompts_per_update'] == cfg['train_questions']
        write_json(stage / 'protocol.json', settings)
        write_json(stage / 'clock.json', {'started': time.time(), 'deadline': deadline})
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = str(sock.getsockname()[1])
        train_env = {'TT_ARM':'ttrl', 'OUT': str(stage), 'TT_DATA':'',
                     'TT_CHECKPOINT':str(checkpoint), 'TT_REDACTED_TASK':str(out / 'private' / task),
                     'WORLD_SIZE':'1', 'RANK':'0', 'LOCAL_RANK':'0', 'MASTER_ADDR':'127.0.0.1', 'MASTER_PORT':port}
        launch(f'{name}_train', 'clinical_pact.testtime.pilot_train', cfg['training_min_free_mib'], stage, train_env)
        observed = read(stage / 'training_result.json')
        if observed['steps'] != (cfg['acceptance_updates'] if smoke else cfg['updates']) or observed['training_labels']:
            raise ValueError('incomplete or labeled pilot endpoint')
        if not smoke and not checkpoint_ready(stage / 'model'):
            raise ValueError('pilot endpoint checkpoint is missing shards')
        timing = read(stage / 'timing.json')
        votes = [json.loads(line) for line in (stage / 'votes.jsonl').read_text().splitlines()]
        if len(timing) != observed['steps'] or len(votes) != observed['steps']:
            raise ValueError('metrics do not cover the completed training updates')
        write_json(stage / 'training_aggregate.json', {**observed,
                   'nonzero_advantage_steps': sum(r['nonzero_advantages_after']>0 for r in votes),
                   'seconds': sum(row['seconds'] for row in timing),
                   'peak_reserved_mib': max(row['peak_reserved_bytes'] for row in timing)/2**20})
        return stage / 'model'

    def evaluate_checkpoint(name, checkpoint):
        stage = out / name
        stage.mkdir(mode=0o700, exist_ok=True)
        launch(f'{name}_evaluate', 'clinical_pact.testtime.continuous_pilot', cfg['evaluation_min_free_mib'], stage,
               {'Q_STAGE':str(stage), 'Q_MAJ':str(int(name == 'frozen')), 'TT_CHECKPOINT':str(checkpoint)})

    def release(names, final=False):
        result = analyze(out, cfg, names)
        result['training'] = {name: read(out / name / 'training_aggregate.json') for name in ('check', *names)
                              if (out / name / 'training_aggregate.json').is_file()}
        result['phase_receipts'] = phases
        report(out, result, final)

    train('check', 'XRay', base, smoke=True)
    evaluate_checkpoint('frozen', base)
    xray = train('xray', 'XRay', base)
    evaluate_checkpoint('xray', xray)
    release(['frozen','xray'])
    sequential = train('sequential', 'Fundus', xray)
    evaluate_checkpoint('sequential', sequential)
    reset = train('reset', 'Fundus', base)
    evaluate_checkpoint('reset', reset)
    release(['frozen','xray','sequential','reset'], final=True)
    write_json(out / 'progress.json', {'phase':'complete','state':'finished'})


def main():
    out = Path(os.environ['OUT'])
    cfg = read(out / 'protocol.json')
    pilot = read(out / 'pilot_protocol.json')
    if os.environ.get('Q_STAGE'):
        evaluate(out, cfg, pilot)
    else:
        with (out / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run(out, cfg, pilot)
            except Exception as error:
                write_json(out / 'failure.json', {'type': type(error).__name__, 'message': str(error)})
                raise


if __name__ == '__main__':
    main()
