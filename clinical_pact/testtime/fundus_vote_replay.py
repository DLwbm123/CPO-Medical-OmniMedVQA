"""Replay the fixed Fundus questions at frozen boundaries and rotate their options."""
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import time

from .choices import choice_view_k
from .probe import input_for, sample_answers
from .replication import image_paired_interval
from .tt_data import load_labeled_eval, load_unlabeled
from .votes import vote_decision
from ..score_retained_checkpoints import write_json
from ..supervise_semantic_replay import run_workers


ARMS = ('base', 'xray', 'sequential', 'reset')


def read(path):
    return json.loads(path.read_text())


def study(run, cfg):
    old = run.parent / 'run37'
    source = Path(os.environ['TT_DATA']) / 'MedicalVQA_Fundus'
    ids = read(old / 'private/Fundus_stream_ids.json')
    items = load_unlabeled(old / 'private/Fundus', 'train', cfg['seed'])
    table = {item.id: (item, gold) for item, gold in load_labeled_eval(source, 'train', include_ids=set(ids))}
    if len(ids) != len(set(ids)) or len(ids) != 800 or [item.id for item in items] != ids:
        raise ValueError('Fundus stream does not match the frozen run37 order')
    if any(table[item.id][0] != item for item in items):
        raise ValueError('labeled audit row disagrees with the redacted stream')
    return old, [table[qid] for qid in ids]


def votes_from_sample(sample, letters):
    counts = [round(p * 16) for p in sample['marginal']]
    if len(counts) != len(letters)+1 or sum(counts) != 16:
        raise ValueError('sampling did not account for exactly 16 responses')
    answers = [letter for letter, count in zip([*letters, None], counts, strict=True) for _ in range(count)]
    return asdict(vote_decision(answers, letters))


def worker(run, cfg, arm, phase):
    import torch
    from ..validate_development import load_checkpoint

    old, items = study(run, cfg)
    sampling = read(old / 'pilot_protocol.json')
    path = Path(os.environ['ROOT']) / 'models/base' if arm == 'base' else old / arm / 'model'
    model, processor = load_checkpoint(path, 0, cfg['seed'])
    start = time.monotonic()
    out = run / 'private' / f'{arm}_{phase}.json'
    rows = read(out) if out.exists() else []
    if [r['id'] for r in rows] != [item.id for item, _ in items[:len(rows)]]:
        raise ValueError('partial replays do not match the frozen cohort')
    with torch.inference_mode():
        for i in range(len(rows), len(items)):
            item, gold = items[i]
            if phase == 'original':
                offsets = range(1)
            else:
                offsets = range(int(arm in ('base', 'xray')), len(item.letters))
            decisions = []
            for offset in offsets:
                if offset:
                    view, mapping = choice_view_k(item, offset)
                else:
                    view, mapping = item, tuple(item.letters)
                gold_view = mapping[item.letters.index(gold)]
                x = input_for(processor, view, sampling['prompt'])
                # Match each question seed across arms and rotations.
                sampled = sample_answers(model, processor.tokenizer, x, item.letters, gold_view,
                                         sampling, cfg['seed'] + i)
                d = votes_from_sample(sampled, item.letters)
                pred = d['pseudo_label']
                content = item.letters[mapping.index(pred)] if pred else None
                decisions.append({**d, 'content': content, 'rotation': offset})
            rows.append({'id': item.id, 'views': decisions})
            if (i+1) % 25 == 0 or i+1 == len(items):
                write_json(out, rows)
                write_json(run / f'{arm}_{phase}_progress.json', {'done': i+1, 'total': len(items),
                           'seconds': time.monotonic()-start, 'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20})
    if len(rows) != len(items):
        raise ValueError('incomplete inference')


def log_votes(old, arm, ids):
    rows = []
    with (old / arm / 'votes.jsonl').open() as f:
        for step, line in enumerate(f, 1):
            entry = json.loads(line)
            if entry['step'] != step or len(entry['questions']) != 4:
                raise ValueError('the historical step counts are inconsistent')
            rows.extend(entry['questions'])
    if [r['id'] for r in rows] != ids:
        raise ValueError('historical vote order differs from the replay cohort')
    return rows


def vote_stats(d, gold, cutoff):
    label = d['pseudo_label']
    peak = d['peak']
    return {'correct': int(label == gold), 'high': int(peak >= cutoff),
            'high_wrong': int(peak >= cutoff and label is not None and label != gold),
            'high_wrong_a': int(peak >= cutoff and label == 'A' and label != gold),
            'majority_a': int(label == 'A'), 'abstain': int(label is None)}


def compare_votes(cfg, items, historical, frozen):
    import numpy as np

    rows = {}
    for lo, hi in cfg['windows']:
        selected = slice((lo-1)*4, hi*4)
        observed = list(historical[selected])
        reference = list(frozen[selected])
        cohort = items[selected]
        golds = [gold for _, gold in cohort]
        paths = [str(item.image) for item, _ in cohort]
        h = [vote_stats(x, y, cfg['vote_cutoff']) for x, y in zip(observed, golds, strict=True)]
        f = [vote_stats(x, y, cfg['vote_cutoff']) for x, y in zip(reference, golds, strict=True)]
        result = {}
        for key in h[0]:
            a = np.asarray([r[key] for r in h])
            b = np.asarray([r[key] for r in f])
            result[key] = {'recorded_n': int(a.sum()), 'frozen_n': int(b.sum()),
                           **image_paired_interval(a-b, paths, cfg)}
        rows[f'{lo}-{hi}'] = result
    return rows


def rotation_counts(cfg, items, grid, selected):
    summary = Counter()
    paired, images = [], []
    conditional, conditional_images = [], []
    for i in selected:
        item, gold = items[i]
        views = grid[i]
        original = views[0]['pseudo_label']
        others = views[1:]
        summary['questions'] += 1
        summary['original_a'] += original == 'A'
        summary['original_correct'] += original == gold
        summary['rotated_correct'] += sum(v['content'] == gold for v in others)
        summary['rotated_count'] += len(others)
        summary['a_on_rotations'] += sum(v['pseudo_label'] == 'A' for v in others)
        summary['original_a_content_on_rotations'] += sum(v['content'] == 'A' for v in others)
        summary['abstain_on_rotations'] += sum(v['pseudo_label'] is None for v in others)
        position = sum(v['pseudo_label'] == 'A' for v in others)
        content = sum(v['content'] == 'A' for v in others)
        paired.append((position-content)/len(others))
        images.append(str(item.image))
        if original is not None:
            summary['original_valid'] += 1
            summary['valid_original_rotation_count'] += len(others)
            summary['position_same'] += sum(v['pseudo_label'] == original for v in others)
            summary['content_same'] += sum(v['content'] == original for v in others)
        if original == 'A' and gold != 'A':
            summary['original_wrong_a'] += 1
            summary['wrong_a_rotation_count'] += len(others)
            conditional.append(paired[-1])
            conditional_images.append(images[-1])
            summary['wrong_a_follow_position'] += position
            summary['wrong_a_follow_content'] += content
            summary['wrong_a_entire_cycle_position'] += position == len(others)
            summary['wrong_a_entire_cycle_content'] += content == len(others)
    result = dict(summary)
    if paired:
        result['a_position_minus_a_content'] = image_paired_interval(paired, images, cfg)
    if conditional:
        result['conditional_a_position_minus_a_content'] = image_paired_interval(conditional, conditional_images, cfg)
    return result


def aggregate(run, cfg, final=False):
    old, items = study(run, cfg)
    ids = [item.id for item, _ in items]
    live = {arm: log_votes(old, arm, ids) for arm in cfg['branches']}

    def get(arm, phase):
        rows = read(run / 'private' / f'{arm}_{phase}.json')
        if [r['id'] for r in rows] != ids:
            raise ValueError('prediction cohort and order changed')
        return [r['views'] for r in rows]

    baseline = {arm: get(arm, 'original') for arm in cfg['branches'].values()}
    result = {'windows': {arm: compare_votes(cfg, items, live[arm],
                           [q[0] for q in baseline[control]])
                          for arm, control in cfg['branches'].items()}}
    if final:
        logged_wrong_a = [i for i, (item, gold) in enumerate(items) if i >= 400
                          and vote_stats(live['sequential'][i], gold, cfg['vote_cutoff'])['high_wrong_a']]
        result['logged_late_wrong_a_questions'] = len(logged_wrong_a)
        result['rotation'] = {}
        for arm in ARMS:
            extra = get(arm, 'rotations')
            grid = [a+b for a, b in zip(baseline[arm], extra, strict=True)] if arm in baseline else extra
            for (item, _), variants in zip(items, grid, strict=True):
                if [v['rotation'] for v in variants] != list(range(len(item.letters))):
                    raise ValueError('missing rotation')
            result['rotation'][arm] = {'full_stream': rotation_counts(cfg, items, grid, range(len(items))),
                                       'logged_late_wrong_a': rotation_counts(cfg, items, grid, logged_wrong_a)}
    stem = 'result' if final else 'boundary'
    write_json(run / f'fundus_vote_replay_{stem}.json', result)
    report(run, result, stem)
    return result


def report(run, result, stem):
    title = '# Fundus 冻结投票与选项轮转诊断'
    arms = {'base':'基座', 'xray':'XRay 边界', 'reset':'Fundus 重启终点', 'sequential':'顺序终点'}
    lines = [title, '', '此诊断复用同一批 800 道适应题。模型保持冻结，金标仅用于离线统计。',
             '每个视图重新采样 16 次。高票错答指至少 15 票投给同一个错误选项。',
             '', '| 分支 | 步数 | 题数 | 正确率 冻结起点 → 实际训练 | 高票错答 冻结起点 → 实际训练 |',
             '|---|---|---:|---|---|']
    for arm, windows in result['windows'].items():
        for window, stats in windows.items():
            n = stats['correct']['n']
            cells = []
            for k in ('correct', 'high_wrong'):
                d = stats[k]
                lo, hi = d['ci95']
                cells.append(f'{d["frozen_n"]/n:.2%} → {d["recorded_n"]/n:.2%} '
                             f'（{d["estimate"]*100:+.2f} pp [{lo*100:+.2f}, {hi*100:+.2f}]）')
            label = '继承 XRay' if arm == 'sequential' else '从基座重启'
            lines.append(f'| {label} | {window} | {n} | {cells[0]} | {cells[1]} |')
    lines.extend(['', '括号内为实际训练相对各自冻结起点的差异，以及图像级配对 95% 自助区间。'])
    if 'rotation' in result:
        lines.extend(['', f'轮转涵盖每道题的所有循环位置。原日志后半段高票错误 A 子集含 {result["logged_late_wrong_a_questions"]} 题。',
                      '对子集中各检查点重投仍选错 A 的题，从所有非零轮转统计两种模式。',
                      '', '| 检查点 | 重投仍选错 A | 非零轮转数 | 继续选字母 A | 跟随原 A 内容 |',
                      '|---|---:|---:|---:|---:|'])
        for arm, subsets in result['rotation'].items():
            s = subsets['logged_late_wrong_a']
            lines.append(f'| {arms[arm]} | {s.get("original_wrong_a",0)} | {s.get("wrong_a_rotation_count",0)} | '
                         f'{s.get("wrong_a_follow_position",0)} | {s.get("wrong_a_follow_content",0)} |')
        lines.extend(['', '| 同一 133 题的全部非零轮转 | 继续选字母 A | 跟随原 A 内容 |',
                      '|---|---:|---:|'])
        for arm, subsets in result['rotation'].items():
            s = subsets['logged_late_wrong_a']
            n = s['rotated_count']
            lines.append(f'| {arms[arm]} | {s.get("a_on_rotations",0)}/{n} | '
                         f'{s.get("original_a_content_on_rotations",0)}/{n} |')
        lines.extend(['', '字母 A 始终对应首位，结果无法拆开两者。终点重投反映终点行为，实际训练日志来自逐步变化的检查点。'])
    path = run / f'FUNDUS_VOTE_REPLAY_{stem.upper()}_ZH.md'
    temp = path.with_suffix('.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(path)


def available(cfg):
    lines = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    free = {int(gpu): int(mib) for gpu, mib in (line.split(',') for line in lines.splitlines())}
    return [card for card in cfg['gpu_order'] if free[card] >= cfg['minimum_free_mib']]


def main():
    run = Path(os.environ['OUT'])
    cfg = read(run / 'protocol.json')
    if arm := os.environ.get('Q_ARM'):
        worker(run, cfg, arm, os.environ['Q_PHASE'])
        return
    started = time.time()
    deadline = started + cfg['max_wall_seconds']
    with (run / 'clock.json').open('x') as f:
        json.dump({'started': started, 'deadline': deadline}, f)
    (run / 'private').mkdir(mode=0o700)
    try:
        study(run, cfg)
        receipts = []
        for phase, tasks in [('original', ['base', 'xray']), ('rotations', list(ARMS))]:
            while tasks:
                if time.time() >= deadline:
                    raise RuntimeError('GPU admission exceeded the pilot deadline')
                cards = available(cfg)
                if not cards:
                    write_json(run / 'progress.json', {'state':'waiting_for_memory', 'phase':phase})
                    time.sleep(20)
                    continue
                assignments = list(zip(tasks, cards))
                env = [{'MODULE':'clinical_pact.testtime.fundus_vote_replay','Q_ARM':arm,'Q_PHASE':phase,
                        'CUDA_VISIBLE_DEVICES':str(gpu)} for arm, gpu in assignments]
                write_json(run / 'progress.json', {'state':'running','phase':phase,'active':assignments})
                receipt = run_workers(run, cfg, len(receipts), env, deadline)
                receipts.append({'phase_name':phase,'assignments':assignments,**receipt})
                write_json(run / 'phases.json', receipts)
                if receipt['reason'] != 'completed':
                    raise RuntimeError(f'{phase}: {receipt["reason"]}')
                tasks = tasks[len(assignments):]
            aggregate(run, cfg, final=phase == 'rotations')
        write_json(run / 'progress.json', {'state':'finished'})
    except Exception as exc:
        write_json(run / 'failure.json', {'type':type(exc).__name__, 'message':str(exc)})
        raise


if __name__ == '__main__':
    main()
