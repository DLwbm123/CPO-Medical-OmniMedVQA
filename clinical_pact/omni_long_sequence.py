"""Frozen cohorts and reports for the eight-modality GSPO sequence."""
import json
import os
from pathlib import Path
import random

import numpy as np

from .omni_data import labeled_row, raw_rows
from .omni_temperature import fit_temperature, log_top, pad_logits, read
from .omni_trial import cohorts
from .omni_vision_calibration import calibration
from .score_retained_checkpoints import write_json


def prepare(out, cfg, previous, manifest):
    private = out / 'private'
    if (private / 'splits.json').exists():
        raise FileExistsError('training streams have already been frozen')
    private.mkdir(mode=0o700, exist_ok=True)
    evaluation = dict(cohorts(previous, cfg))
    eval_images = set()
    for task, rows in evaluation.items():
        current = manifest[task]
        ids = [item.id for item, _ in rows]
        images = [str(item.image.resolve()) for item, _ in rows]
        gold = [item.letters.index(label) for item, label in rows]
        flags = current['fit']
        if (ids != current['ids'] or images != current['images'] or gold != current['gold']
                or len(flags) != len(ids) or not all(type(flag) is bool for flag in flags)):
            raise ValueError(f'{task} evaluation rows differ from the frozen temperature split')
        fit, test = ({image for image, use in zip(images, flags, strict=True) if use == flag}
                     for flag in (True, False))
        if not fit or not test or fit & test:
            raise ValueError(f'{task} temperature fit and test images overlap')
        eval_images.update(images)

    root = Path(os.environ['OMNI_DATA'])
    streams = {}
    for task in cfg['stages'][2:]:
        source = root / f'MedicalVQA_{task}'
        image_root = (source / 'images').resolve(strict=True)
        raw = raw_rows(source, 'train')
        disjoint = [r for r in raw if str((image_root / r['image']).resolve()) not in eval_images]
        valid = [entry for row in disjoint if (entry := labeled_row(row, image_root)) is not None]
        random.Random(cfg['split_seed']).shuffle(valid)
        sampled = valid[:cfg['train_questions']]
        overlap = {row['image'] for row in sampled} & eval_images
        ids = [row['id'] for row in sampled]
        if overlap or len(ids) != len(set(ids)) or not ids:
            raise ValueError(f'{task} stream has overlap, duplicate IDs, or no eligible questions')
        # The frozen stream is normally 800 questions. A partial final update
        # consumes the last questions from the same stream if available.
        q = cfg['questions_per_update']
        updates = (len(sampled) + q - 1) // q
        stream = f'private/train_{task}.json'
        ids_file = f'private/ids_{task}.json'
        write_json(out / stream, sampled)
        write_json(out / ids_file, ids)
        streams[task] = {'train_rows': len(raw), 'excluded_eval_image_rows': len(raw) - len(disjoint),
                         'disjoint_rows': len(disjoint), 'skipped_unmatched_gold': len(disjoint) - len(valid),
                         'usable_rows': len(valid), 'selected_rows': len(sampled), 'updates': updates,
                         'selected_images': len({r['image'] for r in sampled}),
                         'evaluation_image_overlap': len(overlap), 'stream_file': stream, 'ids_file': ids_file}

    write_json(private / 'splits.json', read(previous / 'private/splits.json'))
    result = {'evaluation_questions': {k: len(v) for k, v in evaluation.items()},
              'distinct_evaluation_images': len(eval_images), 'streams': streams}
    write_json(out / 'split_summary.json', result)
    write_json(out / 'protocol.json', {**cfg, 'data_verification': result})


def checked_correct(records, spec):
    if [r['id'] for r in records] != spec['ids']:
        raise ValueError('prediction order differs from the frozen cohort')
    return np.asarray([r['correct'] for r in records], dtype=bool)


def summarize_stage(cfg, stage, model_result, predictions, legal_logits, manifest):
    acquired = cfg['stages'][:stage]
    fit_tasks = acquired or [cfg['first_task']]
    data = {}
    for task, spec in manifest.items():
        logits = pad_logits(legal_logits[task])
        records = predictions[task]
        correct = checked_correct(records['real'], spec)
        checked_correct(records['black'], spec)
        gold = np.asarray(spec['gold'])
        fit = np.asarray(spec['fit'], dtype=bool)
        if not np.array_equal(logits.argmax(axis=1) == gold, correct):
            raise ValueError(f'{task} logits do not match saved forced-choice correctness')
        data[task] = (logits, gold, fit, correct)

    fit_logits = np.concatenate([data[k][0][data[k][2]] for k in fit_tasks])
    fit_gold = np.concatenate([data[k][1][data[k][2]] for k in fit_tasks])
    fitted = fit_temperature(fit_logits, fit_gold, cfg['temperature_bounds'])
    results = {}
    for task, (logits, _, fit, correct) in data.items():
        metrics = model_result['tasks'][task]
        results[task] = {view: {'accuracy': metrics[view]['accuracy'],
                          **calibration(predictions[task][view], cfg['confidence_cutoff'])}
                         for view in ('real', 'black')}
        for view in ('real', 'black'):
            if abs(results[task][view]['accuracy'] - metrics[view]['accuracy']) > 1e-12:
                raise ValueError('per-question results differ from endpoint aggregate')
        if task in acquired[-1:] and 'greedy' in metrics:
            results[task]['greedy'] = metrics['greedy']
        test = ~fit
        results[task]['test'] = {}
        for name, temperature in [('raw', 1.), ('shared', fitted['temperature'])]:
            score = np.exp(log_top(logits[test], temperature))
            records = [{'confidence': p, 'correct': c} for p, c in zip(score, correct[test], strict=True)]
            results[task]['test'][name] = calibration(records, cfg['confidence_cutoff'])

    group_summary = {}
    for name, tasks in [('trained', acquired), ('untrained', [k for k in data if k not in acquired])]:
        group_summary[name] = {'modalities': tasks}
        for setting in ('raw', 'shared'):
            values = [results[k]['test'][setting] for k in tasks]
            group_summary[name][setting] = ({
                'macro_ece': float(np.mean([v['ece'] for v in values])),
                'high_confidence_wrong': sum(v['high_confidence_wrong'] for v in values),
                'n': sum(v['n'] for v in values)} if values else None)
    return {'tasks': results, 'temperature_fit': {**fitted, 'modalities': fit_tasks}, 'groups': group_summary}


def paired_forgetting(correct, images, learned, cfg):
    """Paired per-image resampling, with a fresh peak inside each replicate."""
    correct = np.asarray(correct, dtype=float)
    _, group = np.unique(images, return_inverse=True)
    sizes = np.bincount(group)
    stage_sums = np.asarray([np.bincount(group, weights=row) for row in correct])
    acc = correct.mean(axis=1)
    drop = acc[learned] - acc[-1]
    peak_drop = acc[learned:].max() - acc[-1]
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    d, f = [], []
    for offset in range(0, cfg['bootstrap_samples'], 500):
        draws = rng.integers(0, len(sizes), size=(min(500, cfg['bootstrap_samples']-offset), len(sizes)))
        a = stage_sums[:, draws].sum(axis=-1) / sizes[draws].sum(axis=-1)
        d.extend(a[learned] - a[-1])
        f.extend(a[learned:].max(axis=0) - a[-1])
    return {
        'learned_at': learned, 'learning_gain': float(acc[learned] - acc[0]),
        'zero_shot_change': float(acc[learned-1] - acc[0]),
        'final_drop': {'estimate': float(drop), 'ci95': np.quantile(d, [.025, .975]).tolist()},
        'peak_forgetting': {'estimate': float(peak_drop), 'ci95': np.quantile(f, [.025, .975]).tolist(),
                            'first_peak_stage': learned + int(acc[learned:].argmax())},
        'questions': len(images), 'image_groups': len(sizes)}


def classify(rows, thresholds):
    scores = [r['final_drop'] for r in rows]
    drops = [p['estimate'] for p in scores]
    bwt = -float(np.mean(drops))
    tol = 1e-12
    if (max(drops) < thresholds['no_problem_max_drop_strict'] - tol
            and bwt >= thresholds['no_problem_min_bwt'] - tol):
        route = 'no_forgetting_problem'
    elif (any(p['estimate'] >= thresholds['clear_forgetting_min_drop'] - tol and p['ci95'][0] > 0 for p in scores)
          or bwt <= thresholds['clear_forgetting_max_bwt'] + tol):
        route = 'clear_forgetting'
    else:
        route = 'inconclusive'
    return {'bwt': bwt, 'decision': route}


def publishable_report(out, cfg, summaries, manifest, private_paths, final):
    stage_numbers = sorted(summaries)
    labels = {0: 'E0', 1: 'L1（E1）', 2: 'L2（E3）'}
    modalities = cfg['stages']
    lines = ['# OmniMedVQA 八模态长序列' + ('结果' if final else '进度'), '',
             '训练顺序为 ' + ' → '.join(modalities) + '。', '']
    matrices = {}
    for view, title in [('real', '真实图强制选择准确率'), ('black', '黑图强制选择准确率')]:
        matrices[view] = {
            f'L{i}': {k: summaries[i]['tasks'][k][view]['accuracy'] for k in modalities} for i in stage_numbers}
        lines.extend([f'## {title}', '', '| 阶段 | ' + ' | '.join(modalities) + ' |',
                      '|---|' + '---:|' * len(modalities)])
        for i in stage_numbers:
            cells = ' | '.join(f'{v:.2%}' for v in matrices[view][f'L{i}'].values())
            lines.append(f'| {labels.get(i, f"L{i}")} | {cells} |')
        lines.append('')

    lines.extend(['## 校准与运行成本', '',
                  '| 阶段 | 共享温度 | 已训练 ECE 原始→共享 | 未训练 ECE 原始→共享 | 高置信错误原始→共享 | 贪心准确率 | 训练耗时 | 训练峰值 | 评测耗时 | 评测峰值 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for i in stage_numbers:
        s = summaries[i]
        groups = s['groups']
        cells = []
        for name in ('trained', 'untrained'):
            raw, shared = (groups[name][method] for method in ('raw', 'shared'))
            cells.append(f'{raw["macro_ece"]:.2%} → {shared["macro_ece"]:.2%}' if raw else '—')
        wrong = [sum(g[method]['high_confidence_wrong'] for g in groups.values() if g[method])
                 for method in ('raw', 'shared')]
        timing = s['timing']
        greedy = s['tasks'][modalities[i-1]].get('greedy') if i else None
        greedy_accuracy = f'{greedy["accuracy"]:.2%}' if greedy else '—'
        train = f'{timing["train_seconds"]/60:.1f} 分钟' if timing.get('train_seconds') else '—'
        train_peak = f'{timing["train_peak_reserved_mib"]/1024:.1f} GiB' if timing.get('train_peak_reserved_mib') else '—'
        lines.append(f'| {labels.get(i, f"L{i}")} | {s["temperature_fit"]["temperature"]:.3f} | '
                     f'{cells[0]} | {cells[1]} | {wrong[0]} → {wrong[1]} | {greedy_accuracy} | {train} | '
                     f'{train_peak} | {timing["eval_seconds"]/60:.1f} 分钟 | {timing["eval_peak_reserved_mib"]/1024:.1f} GiB |')
    lines.extend(['', '校准对比和表内高置信误答使用固定测试半区。显存峰值为 PyTorch 保留显存，完整数据与失败重跑记录见聚合 JSON。', ''])
    for i in stage_numbers[3:]:
        failures = [a for a in summaries[i].get('attempts', []) if a['reason'] != 'completed']
        if failures:
            lines.append(f'- L{i} 保留 {len(failures)} 次失败记录，随后从最近的阶段边界恢复。')

    outcome = {'matrices': matrices, 'stages': summaries}
    if final:
        predictions = {i: read(private_paths[i]) for i in stage_numbers}
        effects = {}
        for learned, task in enumerate(modalities, 1):
            spec = manifest[task]
            values = [checked_correct(predictions[i][task]['real'], spec) for i in stage_numbers]
            p = paired_forgetting(values, spec['images'], learned, cfg)
            p['low_gain'] = p['learning_gain'] < cfg['gate']['low_gain'] - 1e-12
            p['recovered_peak_drop'] = (p['peak_forgetting']['estimate'] >= cfg['gate']['transient_peak'] - 1e-12
                                       and p['final_drop']['estimate'] < cfg['gate']['no_problem_max_drop_strict'] - 1e-12)
            effects[task] = p
        gate = classify([effects[k] for k in modalities[:-1]], cfg['gate'])
        labels_zh = {'no_forgetting_problem': '遗忘不是问题', 'clear_forgetting': '存在明显遗忘', 'inconclusive': '不确定'}
        lines.extend(['', '## 冻结判定', '',
                      f'**{labels_zh[gate["decision"]]}**。前七个模态的平均后向迁移为 {gate["bwt"]*100:+.2f} 个百分点。',
                      '', '| 模态 | 学习增益 | 学习前零样本变化 | 最终下降（95% CI） | 峰值遗忘（95% CI） | 备注 |',
                      '|---|---:|---:|---:|---:|---|'])
        for task, p in effects.items():
            def interval_text(value):
                lo, hi = value['ci95']
                return f'{value["estimate"]*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]'
            notes = []
            if p['low_gain']:
                notes.append('学习增益不足 3 pp')
            if p['recovered_peak_drop']:
                notes.append('峰值下降后回升')
            if task == modalities[-1]:
                notes.append('最后学习，不计入判定')
            lines.append(f'| {task} | {p["learning_gain"]*100:+.2f} | {p["zero_shot_change"]*100:+.2f} | '
                         f'{interval_text(p["final_drop"])} | {interval_text(p["peak_forgetting"])} | {"，".join(notes)} |')
        lines.extend(['', '差值单位为百分点。区间由 10,000 次按图像分组的配对抽样得到，每次重新选择评测峰值。'])
        outcome.update(forgetting=effects, gate=gate)
    name = 'RESULT' if final else 'PROGRESS'
    path = out / f'OMNI_LONG_SEQUENCE_{name}_ZH.md'
    temporary = path.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(path)
    if final:
        write_json(out / 'omni_long_sequence_result.json', outcome)
