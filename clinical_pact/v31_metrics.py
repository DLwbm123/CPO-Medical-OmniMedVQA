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


def step1_decision(arms, cfg):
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
    partitions = read(path).get('partitions',{})
    last = read(run/f'e{stage}'/'private'/'decisions.json')
    result = {}
    for task, pieces in partitions.items():
        bits = last[task]['candidate']
        width = 4 if task=='medbook' else 1
        result[task] = {}
        for label, views in pieces.items():
            merged = [all(bits[i] for i in views[j:j+width]) for j in range(0,len(views),width)]
            result[task][label] = {'questions':len(merged),'flips':len(merged)-sum(merged),
                                  'flip_rate':1-sum(merged)/len(merged)}
    return result


def run_metrics(run, step0=None, historical_kind='gspo'):
    stages = {f's{i}':stage_tasks(run,i) for i in (1,2,3)}
    if step0 is not None:
        for stage, key in [('s2',f'{historical_kind}_pathvqa'),('s3',f'{historical_kind}_slake')]:
            for task in ('pathvqa','slake'):
                if task in stages[stage]:
                    d = step0['tasks'][task][key]
                    stages[stage][task].update(forced_binary={k:d[k] for k in ('real','black')},
                                               image_dependence=d['image_dependence'])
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
