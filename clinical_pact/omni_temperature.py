"""Fit and evaluate temperature transfer using fixed image-disjoint splits."""
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from .omni_vision_calibration import calibration, pc
from .score_retained_checkpoints import write_json

METHODS=('raw','shared','oracle')
RANK_METRICS=('auroc','selective_25','selective_50')
METHOD_LABEL={'raw':'原始','shared':'共享温度','oracle':'本模态温度'}


def read(path):
    return json.loads(path.read_text())


def pad_logits(rows):
    if not rows or any(len(r) not in (2,3,4) or not np.isfinite(r).all() for r in rows):
        raise ValueError('expected two to four finite legal logits per question')
    logits=np.full((len(rows),4),-np.inf)
    for i,r in enumerate(rows):
        logits[i,:len(r)]=r
    return logits


def log_top(logits,temperature):
    top=logits.argmax(axis=1)
    row=np.arange(len(logits))
    centered=(logits-logits[row,top,None])/temperature
    other=centered.copy()
    other[row,top]=-np.inf
    return -np.log1p(np.exp(other).sum(axis=1))


def fit_temperature(logits,gold,bounds):
    indices=np.arange(len(gold))
    if not len(gold) or not np.isfinite(logits[indices,gold]).all():
        raise ValueError('invalid fitting labels')
    gaps=logits.max(axis=1)-logits[indices,gold]

    def loss(t):
        return float(np.mean(-log_top(logits,t)+gaps/t))
    fit=minimize_scalar(lambda u:loss(math.exp(u)),bounds=tuple(map(math.log,bounds)),method='bounded',
                        options={'xatol':1e-10})
    if not fit.success:
        raise RuntimeError('temperature fit failed')
    fitted=min((bounds[0],math.exp(fit.x),bounds[1]),key=loss)
    return {'temperature':float(fitted),'n_fit':len(gold),'nll_raw':loss(1.),'nll_fit':loss(fitted)}


def bootstrap_weights(images,cfg,rng=None):
    _,groups=np.unique(images,return_inverse=True)
    n_groups=len(set(groups))
    if rng is None:
        rng=np.random.default_rng(cfg['bootstrap_seed'])
    counts=rng.multinomial(n_groups,np.full(n_groups,1/n_groups),size=cfg['bootstrap_samples'])
    return np.concatenate((np.ones((1,len(images)),dtype=counts.dtype),counts[:,groups]))


def divide(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y!=0)


def discrimination(scores,correct,weights):
    """Per-bootstrap Mann–Whitney AUC and top-coverage accuracy with fixed tie-break."""
    order=np.argsort(scores,kind='stable')
    sorted_scores=scores[order]
    blocks=np.r_[0,np.flatnonzero(sorted_scores[1:]!=sorted_scores[:-1])+1]
    w=weights[:,order]
    positive=np.add.reduceat(w*correct[order],blocks,axis=1)
    negative=np.add.reduceat(w*~correct[order],blocks,axis=1)
    wins=(positive*(negative.cumsum(axis=1)-.5*negative)).sum(axis=1)
    auc=divide(wins,positive.sum(axis=1)*negative.sum(axis=1))

    order=np.argsort(-scores,kind='stable')
    w=weights[:,order]
    before=w.cumsum(axis=1)-w
    total=w.sum(axis=1)
    output={'auroc':auc}
    for fraction in (.25,.50):
        k=np.ceil(total*fraction).astype(int)
        selected=np.minimum(np.maximum(k[:,None]-before,0),w)
        output[f'selective_{int(fraction*100)}']=divide((selected*correct[order]).sum(axis=1),k)
    return output


def interval(draws):
    boot=draws[1:]
    valid=boot[np.isfinite(boot)]
    return {'estimate':float(draws[0]) if np.isfinite(draws[0]) else None,
            'ci95':np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,
            'valid_draws':len(valid)}


def format_split(manifest):
    result={}
    for task,src in manifest.items():
        fit=np.asarray(src['fit'],dtype=bool)
        image=np.asarray(src['images'],dtype=str)
        if not fit.any() or fit.all() or set(image[fit])&set(image[~fit]) or len(set(src['ids']))!=len(fit):
            raise ValueError('each modality needs image-disjoint fit and test questions')
        result[task]={'fit':fit,'gold':np.asarray(src['gold'],dtype=int),'test_images':image[~fit],
                      'n_fit':int(fit.sum()),'n_test':int((~fit).sum()),
                      'n_fit_images':len(set(image[fit])),'n_test_images':len(set(image[~fit]))}
    return result


def describe_group(mods,arm,method,cells,draws,other=None):
    rows=[cells[k][arm][method] for k in mods]
    ranks={}
    for metric in RANK_METRICS:
        values=[]
        for k in mods:
            local=draws[k][arm][method][metric]
            if other:
                a,m=other
                local=local-draws[k][a][m][metric]
            values.append(local)
        v=np.stack(values)
        # Retain the same modality set across all draws for the macro statistic.
        ranks[metric]=interval(v.mean(axis=0))
    return {'n_test':sum(r['n'] for r in rows),'ece_macro':float(np.mean([r['ece'] for r in rows])),
            'high_confidence_wrong':sum(r['high_confidence_wrong'] for r in rows),
            'high_confidence_n':sum(r['high_confidence_n'] for r in rows),'ranking':ranks}


def analyze(out,cfg):
    manifest=read(out/'private'/'fit_test.json')
    split=format_split(manifest)
    arms=cfg['endpoints']
    scores={}
    fits={}
    for arm in arms:
        original=read(out/'private'/f'{arm}.json')
        if original.keys()!=split.keys():
            raise ValueError('stored logits are missing a modality')
        logits=scores[arm]={k:pad_logits(v) for k,v in original.items()}
        use=cfg['trained_modalities'][arm] or [cfg['e0_fit_reference']]
        for k,part in split.items():
            if (len(logits[k])!=len(part['fit'])
                    or not np.isfinite(logits[k][np.arange(len(logits[k])),part['gold']]).all()):
                raise ValueError('stored scores do not align to the frozen split')
        x=np.concatenate([logits[k][split[k]['fit']] for k in use])
        y=np.concatenate([split[k]['gold'][split[k]['fit']] for k in use])
        fits[arm]={'shared_sources':use,'shared':fit_temperature(x,y,cfg['temperature_bounds']),
                   'oracle':{k:fit_temperature(logits[k][s['fit']],s['gold'][s['fit']],cfg['temperature_bounds'])
                             for k,s in split.items()}}

    cells,draws={},{}
    independent=np.random.SeedSequence(cfg['bootstrap_seed']).spawn(len(split))
    for (task,s),seed in zip(split.items(),independent,strict=True):
        weights=bootstrap_weights(s['test_images'],cfg,np.random.default_rng(seed))
        cells[task],draws[task]={},{}
        for arm in arms:
            cells[task][arm],draws[task][arm]={},{}
            x=scores[arm][task][~s['fit']]
            y=s['gold'][~s['fit']]
            correct=x.argmax(axis=1)==y
            temperatures=(1.,fits[arm]['shared']['temperature'],fits[arm]['oracle'][task]['temperature'])
            for method,t in zip(METHODS,temperatures,strict=True):
                ranking=log_top(x,t)
                confidence=np.exp(ranking)
                ds=discrimination(ranking,correct,weights)
                draws[task][arm][method]=ds
                rows=[{'confidence':p,'correct':c} for p,c in zip(confidence,correct,strict=True)]
                result=calibration(rows,cfg['high_confidence_cutoff'])
                cells[task][arm][method]={'temperature':t,**result,
                                           'ranking':{k:interval(v) for k,v in ds.items()}}
        for arm in arms:
            for m,d in draws[task][arm].items():
                r=cells[task][arm][m]
                r['paired_vs_same_endpoint_raw']={k:interval(v-draws[task][arm]['raw'][k]) for k,v in d.items()}
                r['paired_vs_e0_raw']={k:interval(v-draws[task]['E0']['raw'][k]) for k,v in d.items()}

    groups={}
    for arm in arms:
        trained=cfg['trained_modalities'][arm]
        groups[arm]={}
        for key,mods in [('trained',trained),('untrained',[k for k in split if k not in trained])]:
            if mods:
                formats={m:describe_group(mods,arm,m,cells,draws) for m in METHODS}
                groups[arm][key]={'modalities':mods,'methods':formats,
                    'e0_raw_same_modalities':describe_group(mods,'E0','raw',cells,draws),
                    'paired_raw_vs_e0_raw':describe_group(mods,arm,'raw',cells,draws,('E0','raw'))['ranking'],
                    'paired_shared_vs_same_endpoint_raw':describe_group(mods,arm,'shared',cells,draws,(arm,'raw'))['ranking']}
            else:
                groups[arm][key]=None
    split_counts={k:{f:v for f,v in part.items() if f.startswith('n_')} for k,part in split.items()}
    return {'protocol':cfg,'inference':read(out/'inference_result.json'),'split_counts':split_counts,
            'temperatures':fits,'test_by_modality':cells,'group_summary':groups}


def short_auc(row):
    v=row['estimate']
    return f'{v:.3f}' if v is not None else '—'


def signed_ci(x,scale=1.):
    if x['estimate'] is None or x['ci95'] is None:
        return '—'
    precision=3 if scale==1. else 2
    n=x['estimate']*scale
    a,b=(v*scale for v in x['ci95'])
    return f'{n:+.{precision}f} [{a:+.{precision}f}, {b:+.{precision}f}]'


def rank_row(metrics):
    values=[]
    for metric in RANK_METRICS:
        row=metrics[metric]
        fn=short_auc if metric=='auroc' else lambda cell:pc(cell['estimate'])
        result=fn(row)
        if row['ci95']:
            lo,hi=(fn({'estimate':v}) for v in row['ci95'])
            result+=f' [{lo}, {hi}]'
        values.append(result)
    return values


def report(out,result):
    n=result['inference']['n']
    lines=['# OmniMedVQA 未训练模态置信漂移与温度迁移','',
           f'四个检查点补采真实图合法选项 logits，共 {n:,} 次逐题推理。分析覆盖同一套冻结队列，采用由图像分组的拟合和测试半区。所有温度仅使用拟合半区的标签，以合法选项负对数似然为目标。',
           '', '## 预测校准迁移','',
           '| 检查点 | 组 | 模态数 | 共享温度 | 同组 E0 ECE | 原始 ECE | 共享 ECE | 本模态 ECE | 高置信错误（原始 / 共享 / 本模态） |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,groups in result['group_summary'].items():
        for key,row in groups.items():
            if row is None:
                continue
            title='已训练' if key=='trained' else '未训练'
            vals=[row['methods'][m] for m in METHODS]
            eces=' | '.join(pc(v['ece_macro']) for v in vals)
            errors=' / '.join(str(v['high_confidence_wrong']) for v in vals)
            lines.append(f"| {arm} | {title} | {len(row['modalities'])} | {result['temperatures'][arm]['shared']['temperature']:.3f} | "
                         f"{pc(row['e0_raw_same_modalities']['ece_macro'])} | {eces} | {errors} |")
    lines+=['','E0 的共享温度仅用 Dermoscopy 的拟合半区，E0 本身的八个模态均归入未训练组。ECE 为 10 箱等宽 top-label ECE，组内对模态等权。高置信错误以 0.9 为阈值，组内报告题数合计。','',
            '## 每个模态的拟合与测试样本','',
            '| 模态 | 拟合题 / 图像 | 测试题 / 图像 |','|---|---:|---:|']
    for task,r in result['split_counts'].items():
        lines.append(f"| {task} | {r['n_fit']} / {r['n_fit_images']} | {r['n_test']} / {r['n_test_images']} |")
    lines+=['','## 每个模态的校准','',
            '| 模态 | 检查点 | 本模态温度 | 原始 ECE / 错误数 | 共享 ECE / 错误数 | 本模态 ECE / 错误数 |',
            '|---|---|---:|---:|---:|---:|']
    for task,arms in result['test_by_modality'].items():
        for arm,methods in arms.items():
            values=' | '.join(f"{pc(methods[m]['ece'])} / {methods[m]['high_confidence_wrong']}" for m in METHODS)
            lines.append(f"| {task} | {arm} | {methods['oracle']['temperature']:.3f} | {values} |")
    lines+=['','## 每个模态的排序与选择性准确率','',
            '每个条件均报告区间。右三列使用与同检查点原始配置共用的图像级 10,000 次自助抽样，报告配对变化。覆盖率采用向上取整，置信度并列时使用固定题目顺序。AUROC 的并列分数计半分。','',
            '| 模态 | 检查点 | 条件 | AUROC（95% 区间） | 25% 覆盖准确率 | 50% 覆盖准确率 | 配对 ΔAUROC | 配对 Δ25%（百分点） | 配对 Δ50%（百分点） |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for task,arms in result['test_by_modality'].items():
        for arm,methods in arms.items():
            for m,r in methods.items():
                rank=rank_row(r['ranking'])
                delta=[signed_ci(r['paired_vs_same_endpoint_raw'][k],1. if k=='auroc' else 100.) for k in RANK_METRICS]
                lines.append('| '+' | '.join([task,arm,METHOD_LABEL[m],*rank,*delta])+' |')
    lines+=['','## 按训练状态汇总的排序指标','',
            '| 检查点 | 组 | 条件 | AUROC | 25% 选择性准确率 | 50% 选择性准确率 |',
            '|---|---|---|---:|---:|---:|']
    for arm,groups in result['group_summary'].items():
        for k,g in groups.items():
            if g is None:
                continue
            title='已训练' if k=='trained' else '未训练'
            for method in METHODS:
                values=rank_row(g['methods'][method]['ranking'])
                lines.append('| '+' | '.join([arm,title,METHOD_LABEL[method],*values])+' |')
    lines+=['','## 每个模态的原始置信度相对 E0 的排序变化','',
            '| 模态 | 检查点 | 配对 ΔAUROC | 配对 Δ25%（百分点） | 配对 Δ50%（百分点） |',
            '|---|---|---:|---:|---:|']
    for task,arms in result['test_by_modality'].items():
        for arm,methods in arms.items():
            if arm=='E0':
                continue
            d=methods['raw']['paired_vs_e0_raw']
            change=[signed_ci(d[m],1. if m=='auroc' else 100.) for m in RANK_METRICS]
            lines.append('| '+' | '.join([task,arm,*change])+' |')
    lines+=['','## 组内排序指标相对 E0 的变化','',
            '| 检查点 | 组 | 原始 AUROC | 原始 25% / 50% 准确率 | ΔAUROC | Δ25%（百分点） | Δ50%（百分点） |',
            '|---|---|---:|---:|---:|---:|---:|']
    for arm,groups in result['group_summary'].items():
        for k,g in groups.items():
            if g is None:
                continue
            title='已训练' if k=='trained' else '未训练'
            a=g['methods']['raw']['ranking']
            d=g['paired_raw_vs_e0_raw']
            change=[signed_ci(d[m],1. if m=='auroc' else 100.) for m in RANK_METRICS]
            coverage=' / '.join(pc(a[m]['estimate']) for m in RANK_METRICS[1:])
            lines.append('| '+' | '.join([arm,title,short_auc(a['auroc']),coverage,*change])+' |')
    lines+=['','对 E0 的配对比较对齐同一模态组和同一题集。多选题的选项数和非最高选项分布不同，温度可以改变题目间最高选项概率的排序，因此三种条件都单独计算排序指标。各条件的完整区间、组内指标和配对比较见 [聚合结果](omni_temperature_result.json)。','',
            '此分析基于固定检查点和一个图像分组划分。区间固定拟合温度并重抽测试图像。组级区间在各模态内独立重抽。E2、E5、E6 保持暂停。']
    (out/'OMNI_TEMPERATURE_TRANSFER_ZH.md').write_text('\n'.join(lines)+'\n')


def main():
    out=Path(os.environ['OUT'])
    cfg=read(out/'protocol.json')
    result=analyze(out,cfg)
    write_json(out/'omni_temperature_result.json',result)
    report(out,result)


if __name__=='__main__':
    main()
