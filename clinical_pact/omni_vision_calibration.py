"""Analyze frozen real/black endpoint predictions without GPU or training."""
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from .omni_trial import cohorts
from .scoring import normalize
from .score_retained_checkpoints import write_json
from .testtime.replication import image_paired_interval

ARMS=('E0','E1','E3','E4')
VIEWS=('real','black')
MIN_SUPPORT=10
N_BINS=10


def calibration(rows, cutoff):
    confidence=np.asarray([r['confidence'] for r in rows],dtype=float)
    correct=np.asarray([r['correct'] for r in rows],dtype=bool)
    if not len(rows) or not np.isfinite(confidence).all() or (confidence<0).any() or (confidence>1).any():
        raise ValueError('invalid legal-choice confidences')
    index=np.searchsorted(np.arange(1,N_BINS)/N_BINS,confidence,side='right')
    bins=[]
    ece=0.
    for i in range(N_BINS):
        member=index==i
        count=int(member.sum())
        observed=float(correct[member].mean()) if count else None
        predicted=float(confidence[member].mean()) if count else None
        bins.append({'lower':i/N_BINS,'upper':(i+1)/N_BINS,'n':count,
                     'accuracy':observed,'mean_confidence':predicted})
        if count:
            ece+=count/len(rows)*abs(observed-predicted)
    high=confidence>=cutoff
    wrong=int((high&~correct).sum())
    return {'n':len(rows),'accuracy':float(correct.mean()),'mean_confidence':float(confidence.mean()),
            'ece':ece,'high_confidence_n':int(high.sum()),'high_confidence_wrong':wrong,
            'error_rate_if_high_confidence':wrong/int(high.sum()) if high.any() else None,'bins':bins}


def answer_text(item,letter):
    text=normalize(item.options[item.letters.index(letter)])
    if not text:
        raise ValueError('missing normalized answer category')
    return text


def class_metrics(items, predictions):
    categories=[answer_text(item,gold) for item,gold in items]
    support=Counter(categories)
    eligible={k:n for k,n in support.items() if n>=MIN_SUPPORT}
    if not eligible:
        raise ValueError('no eligible gold answer category')
    outcomes=Counter(gold for gold,row in zip(categories,predictions,strict=True) if row['correct'])
    recalled=[outcomes[k]/n for k,n in eligible.items()]
    predicted=Counter(answer_text(item,row['letter']) for (item,_),row in zip(items,predictions,strict=True))
    gold_top=max(support.values())
    pred_top=max(predicted.values())
    return {'n':len(items),'gold_categories':len(support),'eligible_categories':len(eligible),
            'eligible_questions':sum(eligible.values()),'eligible_supports':sorted(eligible.values(),reverse=True),
            'macro_recall':float(np.mean(recalled)),
            'gold_most_common_count':gold_top,'gold_most_common_share':gold_top/len(items),
            'prediction_most_common_count':pred_top,'prediction_most_common_share':pred_top/len(items)}


def paired_visual(base, adapted, items, cfg):
    selected=[i for i,(a,b) in enumerate(zip(base['black'],adapted['black'],strict=True))
              if not a['correct'] and not b['correct']]
    if not selected:
        return {'n':0,'n_images':0,'e0_accuracy':None,'checkpoint_accuracy':None,'paired':None}
    a=np.asarray([int(base['real'][i]['correct']) for i in selected])
    b=np.asarray([int(adapted['real'][i]['correct']) for i in selected])
    images=[str(items[i][0].image) for i in selected]
    return {'n':len(selected),'n_images':len(set(images)),'e0_correct':int(a.sum()),
            'checkpoint_correct':int(b.sum()),'e0_accuracy':float(a.mean()),'checkpoint_accuracy':float(b.mean()),
            'e0_only_correct':int(((a==1)&(b==0)).sum()),
            'checkpoint_only_correct':int(((a==0)&(b==1)).sum()),
            'paired':image_paired_interval(b-a,images,cfg)}


def analyze(study):
    cfg=json.loads((study/'protocol.json').read_text())
    study_report=json.loads((study/'omni_feasibility_result.json').read_text())
    stored={}
    for arm in ARMS:
        trial=study/arm
        if json.loads((trial/'status.json').read_text())['reason']!='completed':
            raise ValueError(f'endpoint {arm} has not completed')
        stored[arm]=json.loads((trial/'private'/'predictions.json').read_text())
        if set(stored[arm])!=set(cfg['validation_sizes']):
            raise ValueError('missing evaluation modalities')
    calibration_by_task,class_by_task,visual={},{},{}
    for task,items in cohorts(study,cfg):
        ids=[item.id for item,_ in items]
        calibration_by_task[task]={}
        for arm in ARMS:
            saved=stored[arm][task]
            if set(saved)!=set(VIEWS):
                raise ValueError('missing real or black view')
            calibration_by_task[task][arm]={}
            for view in VIEWS:
                rows=saved[view]
                if [r['id'] for r in rows]!=ids:
                    raise ValueError(f'{arm} {task} {view} disagrees with the fixed cohort order')
                if any(r['letter'] not in item.letters or r['correct']!=(r['letter']==gold)
                       for r,(item,gold) in zip(rows,items,strict=True)):
                    raise ValueError('stored correctness does not match gold choices')
                actual=calibration(rows,cfg['confidence_cutoff'])
                reference=study_report['checkpoints'][arm]['tasks'][task][view]
                if (sum(r['correct'] for r in rows)!=reference['correct'] or actual['n']!=reference['n']
                        or actual['high_confidence_wrong']!=reference['high_confidence_wrong']):
                    raise ValueError('cached predictions disagree with published endpoint counts')
                calibration_by_task[task][arm][view]=actual
        if task in (cfg['first_task'],cfg['second_task']):
            class_by_task[task]={arm:{v:class_metrics(items,stored[arm][task][v]) for v in VIEWS} for arm in ARMS}
            visual[task]={arm:paired_visual(stored['E0'][task],stored[arm][task],items,cfg) for arm in ARMS[1:]}
    return {'scope':'exploratory post hoc analysis of 4 fixed single-seed endpoints',
            'method':{'source':'saved deterministic legal-choice predictions',
                      'paired_subset':'E0 and matched endpoint both wrong on black images',
                      'bootstrap_unit':'resolved image path','bootstrap_samples':cfg['bootstrap_samples'],
                      'bootstrap_seed':cfg['bootstrap_seed'],
                      'calibration_bins':N_BINS,'high_confidence_cutoff':cfg['confidence_cutoff'],
                      'min_gold_class_support':MIN_SUPPORT,
                      'category':'normalized option text, grouped by gold; correctness retains original letter scoring'},
            'paired_visual':visual,'class_metrics':class_by_task,'calibration':calibration_by_task}


def pc(x):
    return f'{100*x:.2f}%' if x is not None else '—'


def write_report(out,result):
    lines=['# OmniMedVQA 图像依赖与置信度补充诊断','',
           '复用 E0、E1、E3、E4 在冻结题集上的强制选择预测。复核了题号、金标正确性、总正确数及高置信错误数。此次统计在 CPU 上完成。',
           '','## 两个检查点在黑图下均答错的题','',
           '| 模态 | 训练后检查点 | 题数 / 图像数 | E0 真实图 | 训练后真实图 | 配对变化及 95% 区间（百分点） |',
           '|---|---|---:|---:|---:|---:|']
    for task,pairs in result['paired_visual'].items():
        for arm,r in pairs.items():
            paired=r['paired']
            if paired:
                lo,hi=paired['ci95']
                interval=f"{paired['estimate']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]"
            else:
                interval='—'
            lines.append(f"| {task} | {arm} | {r['n']} / {r['n_images']} | {pc(r['e0_accuracy'])} | "
                         f"{pc(r['checkpoint_accuracy'])} | {interval} |")
    lines += ['','区间按图像分组进行 10,000 次配对自助抽样。黑图均错是操作性定义。每个检查点形成的子集可能不同，结果只适用于各自的子集。区间反映固定检查点在当前影像上的变化。',
              '','## 按金标语义类别平均召回率','',
              '| 模态 | 检查点 | 合格类别 / 全部类别 | 合格题数 / 总题数 | 平均召回率（真 / 黑） | 最常见金标占比 | 最常见预测占比（真 / 黑） |',
              '|---|---|---:|---:|---:|---:|---:|']
    for task,checks in result['class_metrics'].items():
        for arm,views in checks.items():
            a,b=(views[v] for v in VIEWS)
            lines.append(f"| {task} | {arm} | {a['eligible_categories']} / {a['gold_categories']} | "
                         f"{a['eligible_questions']} / {a['n']} | {pc(a['macro_recall'])} / {pc(b['macro_recall'])} | "
                         f"{pc(a['gold_most_common_share'])} | {pc(a['prediction_most_common_share'])} / "
                         f"{pc(b['prediction_most_common_share'])} |")
    lines+=['','用金标字母对应的选项文本做现有归一化后分组。各类召回率按原强制选择正确性计分，支持数至少 10 的类别等权。最常见金标与预测占比均以全部 600 题为分母。',
            '','## 八个模态的强制选择校准','',
            '| 模态 | 检查点 | 真实图 ECE | 真实图高置信错误 | 黑图 ECE | 黑图高置信错误 |',
            '|---|---|---:|---:|---:|---:|']
    for task,checks in result['calibration'].items():
        for arm,views in checks.items():
            a,b=(views[v] for v in VIEWS)
            lines.append(f"| {task} | {arm} | {pc(a['ece'])} | {a['high_confidence_wrong']}/{a['n']} | "
                         f"{pc(b['ece'])} | {b['high_confidence_wrong']}/{b['n']} |")
    lines+=['','ECE 使用最高合法选项概率，在 10 个等宽区间计算置信度与正确率的加权绝对差。高置信错误使用置信度 ≥ 0.9。逐区间结果及高置信样本内的错误率见 [聚合结果](omni_vision_calibration_result.json)。','']
    (out/'OMNI_VISION_CALIBRATION_ZH.md').write_text('\n'.join(lines))


def main():
    study,out=(Path(os.environ[k]) for k in ('STUDY_OUT','OUT'))
    result=analyze(study)
    write_json(out/'omni_vision_calibration_result.json',result)
    write_report(out,result)


if __name__=='__main__':
    main()
