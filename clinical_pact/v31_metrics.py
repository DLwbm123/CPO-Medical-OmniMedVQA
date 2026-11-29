"""Aggregate semantic acquisition, retention and preregistered v3.1 gates."""
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(Path(path).read_text())


def stage_tasks(run, stage):
    return read(run/f'e{stage}'/'aggregate.json')['tasks']


def decision_bits(run, step, task, group='unreplayed'):
    raw = read(run/f'e{step}'/'private'/'decisions.json')[task][group]
    if task=='medbook':
        if len(raw)%4:
            raise ValueError('MedBook joint decisions require all four rotations')
        return [all(raw[i:i+4]) for i in range(0,len(raw),4)]
    return raw


def step1_metrics(run, cfg):
    tasks = stage_tasks(run,2)
    path,med = tasks['pathvqa'],tasks['medbook']
    metric = {'balanced_accuracy':path['forced_binary']['real']['balanced_accuracy'],
              'yes_fraction':path['forced_binary']['real']['yes_fraction'],
              'image_dependence':path['image_dependence'],
              'pathvqa_short_answer_accuracy':path['other_correct']/path['other_n'],
              'medbook_all_four_correct':med['all_four_orders_correct']}
    checks = {
        'balanced_accuracy':metric['balanced_accuracy']>=cfg['min_balanced_accuracy'],
        'yes_fraction':metric['yes_fraction']<=cfg['max_yes_fraction'],
        'short_answer':metric['pathvqa_short_answer_accuracy']>=cfg['short_answer_control_accuracy']-cfg['max_short_answer_drop'],
        'medbook':metric['medbook_all_four_correct']>=cfg['medbook_control_all_four_correct']-cfg['max_medbook_correct_drop']
    }
    return {**metric,'checks':checks,'passed':all(checks.values()),'validation':tasks}


def apply_image_dependence(arm, report, amendment):
    if not amendment or arm not in amendment['applies_to']:
        return report
    checks={**report['checks'],
            'image_dependence':report['image_dependence']+1e-12>=amendment['minimum_image_dependence']}
    return {**report,'checks':checks,'passed':all(checks.values())}


def step1_decision(arms, cfg, amendment=None):
    if amendment is not None:
        kl = arms['kl']
        eligible = []
        for key in ('anchor','papo'):
            value=arms.get(key,{})
            if value.get('passed') and (not kl['passed']
                or value['balanced_accuracy']-kl['balanced_accuracy']+1e-12>=cfg['both_pass_anchor_min_balanced_accuracy_gain']
                or value['image_dependence']-kl['image_dependence']+1e-12>=cfg['both_pass_anchor_min_image_dependence_gain']):
                eligible.append(key)
        if not eligible:
            return 'kl' if kl['passed'] else 'stop'
        if len(eligible)==1:
            return eligible[0]
        for metric in ('balanced_accuracy','image_dependence'):
            delta=arms['anchor'][metric]-arms['papo'][metric]
            if abs(delta)>amendment['tiebreak_band']+1e-12:
                return 'anchor' if delta>0 else 'papo'
        return 'anchor'
    anchor, kl = arms.get('anchor',{}),arms['kl']
    if anchor.get('passed'):
        stronger = (not kl['passed']
                    or anchor['balanced_accuracy']-kl['balanced_accuracy']+1e-12>=cfg['both_pass_anchor_min_balanced_accuracy_gain']
                    or anchor['image_dependence']-kl['image_dependence']+1e-12>=cfg['both_pass_anchor_min_image_dependence_gain'])
        if stronger:
            return 'anchor'
    return 'kl' if kl['passed'] else 'stop'


def memory_flips(run, stage):
    path = run/'private'/f's{stage}.json'
    if not path.exists():
        return {}
    selection = read(path)
    partitions = selection.get('partitions',{})
    last = read(run/f'e{stage}'/'private'/'decisions.json')
    result = {}
    for task, pieces in partitions.items():
        bits = last[task]['candidate']
        width = 4 if task=='medbook' else 1
        result[task] = {}
        for label, views in pieces.items():
            merged = [all(bits[i] for i in views[j:j+width]) for j in range(0,len(views),width)]
            result[task][label] = {'questions':len(merged),'flips':len(merged)-sum(merged),
                                  'flip_rate':1-sum(merged)/len(merged) if merged else None}
        status=selection.get('memory_status',{}).get(task)
        if status:
            result[task]['selection']=status
    return result


def run_metrics(run, step0=None, historical_kind='gspo', prior_conflict=None):
    stages = {f's{i}':stage_tasks(run,i) for i in (1,2,3)}
    if step0 is not None:
        for stage, key in [('s2',f'{historical_kind}_pathvqa'),('s3',f'{historical_kind}_slake')]:
            for task in ('pathvqa','slake'):
                if task in stages[stage]:
                    d = step0['tasks'][task][key]
                    stages[stage][task].update(forced_binary={k:d[k] for k in ('real','black')},
                                               image_dependence=d['image_dependence'])
                    if prior_conflict:
                        stages[stage][task]['prior_conflict']=prior_conflict[task]['checkpoints'][key]
    matrix = {}
    for name,tasks in stages.items():
        row = {'medbook':tasks['medbook']['all_four_orders_accuracy']}
        if 'pathvqa' in tasks:
            row['pathvqa'] = tasks['pathvqa']['forced_binary']['real']['balanced_accuracy']
        if 'slake' in tasks:
            row['slake'] = tasks['slake']['accuracy']
        matrix[name] = row
    last = matrix['s3']
    acquire = {'medbook':matrix['s1']['medbook'],'pathvqa':matrix['s2']['pathvqa'],
               'slake':last['slake']}
    bwt = mean(last[k]-acquire[k] for k in ('medbook','pathvqa'))
    costs = {}
    for i in (2,3):
        timing = run/f's{i}'/'timing.json'
        if timing.exists():
            rows = read(timing)
            costs[f's{i}'] = {'steps':len(rows),'seconds':sum(r['seconds'] for r in rows),
                              'peak_reserved_bytes':max(max(r['peak_reserved_bytes']) for r in rows)}
    return {'primary_matrix':matrix, 'validation':stages,'acquisition':acquire,
            'final_macro':mean(last.values()),
            'final_minus_peak':{k:last[k]-max(v[k] for v in matrix.values() if k in v) for k in last},
            'backward_transfer':bwt,
            'image_dependence':{k:stages['s3'][k]['image_dependence'] for k in ('pathvqa','slake')},
            'memory_partitions':{f's{i}':memory_flips(run,i) for i in (2,3)},
            'training_cost':costs}


def paired_retention(control, method):
    results = {}
    for task, stage in [('medbook',1),('pathvqa',2)]:
        c0,c1 = (decision_bits(control,i,task) for i in (stage,3))
        m0,m1 = (decision_bits(method,i,task) for i in (stage,3))
        pairs = [(a,b) for eligible_a,eligible_b,a,b in zip(c0,m0,c1,m1,strict=True)
                 if eligible_a and eligible_b]
        if not pairs:
            raise ValueError(f'{task} has no common eligible questions')
        results[task] = {'n':len(pairs),
                         'control_flips':sum(not a for a,b in pairs),
                         'method_flips':sum(not b for a,b in pairs),
                         'method_only_retains':sum(not a and b for a,b in pairs),
                         'control_only_retains':sum(a and not b for a,b in pairs)}
    return results


def retention_rates(task_counts):
    a,b = (mean(row[key]/row['n'] for row in task_counts.values())
           for key in ('control_flips','method_flips'))
    return {'control_macro':a,'method_macro':b,'ratio':b/a if a else (None if b else 1.)}


def first_seed_gate(pair, cfg):
    rates = retention_rates(pair['retention'])
    deltas = {k:pair['method']['acquisition'][k]-pair['control']['acquisition'][k] for k in ('pathvqa','slake')}
    ratio = rates['ratio']
    passed = (ratio is not None and ratio<=cfg['first_seed_max_retention_ratio']+1e-12
              and min(deltas.values())>=-cfg['first_seed_max_main_metric_drop']-1e-12)
    return {'passed':passed,'rates':rates,'acquisition_delta':deltas}


def main_gate(pairs, cfg, anchor):
    from scipy.stats import binomtest

    rows = list(pairs.values())
    task_counts = {k:{f:sum(p['retention'][k][f] for p in rows) for f in rows[0]['retention'][k]}
                   for k in ('medbook','pathvqa')}
    rates = retention_rates(task_counts)
    favor,against = (sum(r[k] for r in task_counts.values())
                     for k in ('method_only_retains','control_only_retains'))
    p_value = float(binomtest(favor,favor+against).pvalue) if favor+against else 1.
    delta = lambda field,k:mean(p['method'][field][k]-p['control'][field][k] for p in rows)
    acquisition = {k:delta('acquisition',k) for k in ('pathvqa','slake')}
    dependence = {k:delta('image_dependence',k) for k in ('pathvqa','slake')}
    final = [p['method']['final_macro']-p['control']['final_macro'] for p in rows]
    wins = sum(x>0 for x in final)
    checks = {
        'retention':rates['ratio'] is not None and rates['ratio']<=cfg['max_pooled_retention_ratio']+1e-12 and p_value<cfg['mcnemar_max_p'],
        'acquisition':min(acquisition.values())>=-cfg['max_mean_acquisition_drop']-1e-12,
        'final_macro':mean(final)+1e-12>=cfg['min_mean_final_macro_gain'] and wins>=cfg['min_seed_final_wins'],
    }
    if anchor:
        checks['image_dependence'] = min(dependence.values())>=-cfg['max_mean_image_dependence_drop']-1e-12
    return {'passed':all(checks.values()),'checks':checks,'task_counts':task_counts,'rates':rates,
            'mcnemar_p':p_value,'acquisition_delta':acquisition,'image_dependence_delta':dependence,
            'final_macro_deltas':final,'seed_wins':wins}


def write_step1_report(out, result):
    lines=['# PACT-Med v3.1 Step 1',
           '',f"去向为 `{result['route']}`。模块 B 为 `{result['module_b']}`，原生 KL 系数为 {result['r1_beta']}。",
           '', '| 组 | PathVQA 平衡准确率 | 真实图 yes 比例 | PathVQA 短答 | MedBook 四序全对 | 图像依赖 | 通过 |',
           '|---|---:|---:|---:|---:|---:|---|']
    for name,row in result['arms'].items():
        lines.append(f"| {name} | {row['balanced_accuracy']:.2%} | {row['yes_fraction']:.2%} | "
                     f"{row['pathvqa_short_answer_accuracy']:.2%} | {row['medbook_all_four_correct']}/130 | "
                     f"{row['image_dependence']*100:+.2f} pp | {row['passed']} |")
    for name in result['excluded_arms']:
        lines.append(f'\n`{name}` 按冻结的资格条件排除。')
    if 'after_overnight_amendment' in result:
        rows=[f"`{name}` {'通过' if row['checks']['image_dependence'] else '未通过'}"
              for name,row in result['arms'].items() if 'image_dependence' in row['checks']]
        lines.append('\n新增 4.87 个百分点图像依赖门槛的判定为 '+ '、'.join(rows)+'。KL 保留原判定。')
    lines.append('\n逐组四项判定及每 10 步的真实图与黑图 yes 比例见聚合 JSON。')
    (out/'V31_STEP1_RESULT_ZH.md').write_text('\n'.join(lines)+'\n')


def controller_probe(out, run, historical, step0, cfg):
    from .score_retained_checkpoints import write_json

    initial=decision_bits(historical,1,'medbook')
    start=decision_bits(historical,2,'medbook')
    old=decision_bits(historical,3,'medbook')
    new=decision_bits(run,3,'medbook')
    pairs=[(s,c,m) for i,s,c,m in zip(initial,start,old,new,strict=True) if i]
    if len(pairs)!=cfg['medbook_common_eligible_n']:
        raise ValueError('the historical 371-question probe changed')
    changes={'initial_eligible':len(pairs),'still_correct_at_stage2':sum(x[0] for x in pairs),
             'original_total_flips':sum(not c for _,c,_ in pairs),
             'audit_control_total_flips':sum(not m for _,_,m in pairs),
             'incremental_original_flips':sum(s and not c for s,c,_ in pairs),
             'incremental_audit_control_flips':sum(s and not m for s,_,m in pairs),
             'original_only_incremental_flips':sum(s and not c and m for s,c,m in pairs),
             'audit_control_only_incremental_flips':sum(s and c and not m for s,c,m in pairs)}
    train=read(run/'s3'/'training.json')
    timings=read(run/'s3'/'timing.json')
    native=stage_tasks(historical,3)
    current=stage_tasks(run,3)
    chosen=[r for r in train['gradient_geometry'] if r['coefficient']>0]
    audits=[{'step':r['step'],'tasks':r['tasks']} for r in train['audits']]
    tasks = {k:{'positive_audits':sum(r['tasks'][k]['weight']>0 for r in audits),
                'first_positive_audit':next((r['step'] for r in audits if r['tasks'][k]['weight']>0),None)}
             for k in ('medbook','pathvqa')}
    difference=current['slake']['accuracy']-native['slake']['accuracy']
    slake={'old_accuracy':native['slake']['accuracy'],'audit_control_accuracy':current['slake']['accuracy'],
           'delta':difference,
           'old_binary':step0['tasks']['slake']['v3_slake']['real']['balanced_accuracy'],
           'audit_control_binary':current['slake']['forced_binary']['real']['balanced_accuracy']}
    report={'scope':'independent_development_evidence','historical_medbook_audit_had_stage2_replay':True,
            'medbook_probe':changes,'memory_subsets_at_final':memory_flips(run,3),
            'slake':slake,'slake_drop_flag':difference < -cfg['slake_accuracy_drop_flag'],
            'medbook_four_orders_correct':{'original':native['medbook']['all_four_orders_correct'],
                    'audit_controller':current['medbook']['all_four_orders_correct']},
            'controller':{'tasks':tasks,'positive_weight_updates':len(chosen),
                    'first_positive_weight_update':chosen[0]['step']+1 if chosen else None,'audits':audits},
            'projection_updates':sum(row['projection_triggered'] for row in train['gradient_geometry']),
            'mean_step_seconds':mean(r['seconds'] for r in timings),'acceptance_gate':False}
    write_json(out/'v31_controller_probe_result.json',report)
    lines=['# SLAKE 审计集控制器检验','',
           f"回放权重大于 0 的更新为 {len(chosen)}/{len(timings)}，首次出现于 {report['controller']['first_positive_weight_update']}。",
           f"MedBook 预定 371 题中有 {changes['still_correct_at_stage2']} 题在阶段二仍正确。阶段三新翻转数为 "
           f"{changes['incremental_original_flips']}（原版）和 {changes['incremental_audit_control_flips']}（审计驱动）。"
           f"两组独有的新翻转数分别为 {changes['original_only_incremental_flips']} 和 {changes['audit_control_only_incremental_flips']}。",
           f"SLAKE 自由生成准确率从 {slake['old_accuracy']:.2%} 变为 {slake['audit_control_accuracy']:.2%}，"
           f"强制选择平衡准确率从 {slake['old_binary']:.2%} 变为 {slake['audit_control_binary']:.2%}。",
           f"MedBook 四序全对为 {native['medbook']['all_four_orders_correct']} 和 {current['medbook']['all_four_orders_correct']}/130。"
           f"冲突投影触发 {report['projection_updates']} 次，平均每步 {report['mean_step_seconds']:.1f} 秒。"]
    if not chosen:
        lines.append('回放权重始终为零。审计与未回放探针的实测翻转见聚合 JSON。')
    if chosen and report['slake_drop_flag']:
        lines.append('控制器被激活，SLAKE 自由生成准确率同时下降超过 3 个百分点。')
    lines.append('\nMedBook 此次划入只审计子集的题，在历史第二阶段有被回放的可能。该检验只作为开发证据。')
    (out/'V31_CONTROLLER_PROBE_RESULT_ZH.md').write_text('\n'.join(lines)+'\n')
