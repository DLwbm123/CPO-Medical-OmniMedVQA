"""Prepare fixed labeled streams and image-separated validation cohorts."""
import json
import os
from pathlib import Path
import random

from .scoring import normalize
from .score_retained_checkpoints import write_json
from .testtime.choices import extract_letter
from .testtime.replication import reserve_groups
from .testtime.tt_data import _item, load_labeled_eval, load_unlabeled, parse_options


def raw_rows(task, split):
    return json.loads((task/'jsons'/split/'data.json').read_text())


def gold_letter(question, answer):
    options,letters=parse_options(question)
    letter=extract_letter(answer,letters)
    if letter:
        return letter
    matches=[c for c,value in zip(letters,options,strict=True) if normalize(value)==normalize(answer)]
    return matches[0] if len(matches)==1 else None


def labeled_row(record,images):
    question,answer=(turn['value'] for turn in record['conversations'])
    try:
        gold=gold_letter(question,answer)
    except ValueError:
        return None
    if not gold:
        return None
    item=_item(record,images,question)
    return {'id':item.id,'image':str(item.image),'question':item.question,'options':list(item.options),
            'letters':item.letters,'source_dataset':item.source_dataset,'gold':gold}


def prepare(out, cfg, root, replication):
    private=out/'private'
    private.mkdir(mode=0o700,exist_ok=True)
    if (private/'splits.json').exists():
        raise FileExistsError('the fixed question split is immutable')
    seed=cfg['split_seed']
    training_n=cfg['train_questions']
    target=cfg['holdout_questions']
    origin=cfg['first_task']
    derm=root/f'MedicalVQA_{origin}'
    held=set(json.loads((replication/'private'/'holdout_ids.json').read_text()))
    stream=load_unlabeled(replication/'private'/'stream','train',seed)[:training_n]
    if len(held)!=target or len(stream)!=training_n:
        raise ValueError('Dermoscopy source split differs from the replication')
    derm_images=(derm/'images').resolve(strict=True)
    lookup={str(r['id']):r for r in raw_rows(derm,'train')}
    train1=[labeled_row(lookup[item.id],derm_images) for item in stream]
    if not all(train1) or any(row['question']!=item.question or Path(row['image'])!=item.image
                             for row,item in zip(train1,stream,strict=True)):
        raise ValueError('labeled Dermoscopy stream differs from the frozen replication stream')
    hold1=sorted(load_labeled_eval(derm,'train',include_ids=held),key=lambda pair:pair[0].id)
    seen1={item.image for item,_ in hold1}
    train1_images={Path(r['image']) for r in train1}
    if len(seen1)!=cfg['dermoscopy_holdout_images'] or seen1 & train1_images or held & {r['id'] for r in train1}:
        raise ValueError('Dermoscopy train and holdout overlap')

    summaries={}
    picked=None
    for mode in cfg['candidate_second_tasks']:
        folder=root/f'MedicalVQA_{mode}'
        images=(folder/'images').resolve(strict=True)
        raw=raw_rows(folder,'train')
        if mode=='Microscopy' and len(raw)!=cfg['second_task_source_questions']:
            raise ValueError('Microscopy source denominator changed')
        val={item.image for item,_ in load_labeled_eval(folder,'validation')}
        eligible=[r for r in raw if (images/r['image']).resolve() not in val]
        if len(eligible)<target+training_n:
            summaries[mode]={'reason':'too_few_disjoint_source_questions','available':len(eligible)}
            continue
        reserve, remainder, held_images_count,_=reserve_groups(eligible,images,target,seed)
        hold=sorted(load_labeled_eval(folder,'train',include_ids=reserve),key=lambda pair:pair[0].id)
        training=[entry for row in remainder if (entry:=labeled_row(row,images)) is not None]
        skipped=len(remainder)-len(training)
        if len(training)<training_n:
            summaries[mode]={'reason':'too_few_valid_training_labels','available':len(training),'skipped_unmatched_gold':skipped}
            continue
        random.Random(seed).shuffle(training)
        train2=training[:training_n]
        hold2=hold[:target]
        reserved_images={item.image for item,_ in hold}
        if mode=='Microscopy' and len({item.image for item,_ in hold2})!=cfg['microscopy_holdout_images']:
            raise ValueError('frozen Microscopy image denominator changed')
        if reserved_images&({Path(r['image']) for r in train2}|val):
            raise ValueError('second-task holdout overlaps the training or phase-A validation images')
        picked=mode
        summaries[mode]={'train_questions':len(train2),'holdout_questions':len(hold2),'reserved_questions':len(hold),
                         'holdout_images':len({item.image for item,_ in hold2}),'reserved_images':held_images_count,
                         'skipped_unmatched_gold':skipped,'validation_overlap':0,'training_overlap':0,
                         'excluded_source_rows_sharing_validation_images':len(raw)-len(eligible)}
        break
    if picked is None or picked!=cfg['second_task']:
        raise ValueError('data-selected task differs from the frozen second task')

    pools=[]
    for row in lookup.values():
        if (derm_images/row['image']).resolve() not in seen1|train1_images:
            item=labeled_row(row,derm_images)
            if item:
                pools.append(item)
    n_memory=cfg['memory']['candidate_questions']
    candidates=random.Random(seed).sample(pools,n_memory) if len(pools)>=n_memory else []
    if {Path(r['image']) for r in candidates}&(seen1|train1_images):
        raise ValueError('memory candidate overlaps the Dermoscopy stream or holdout')
    fixed_eval={origin:[item.id for item,_ in hold1],picked:[item.id for item,_ in hold2]}
    for mode,expected in cfg['validation_sizes'].items():
        if mode in fixed_eval:
            continue
        cohort=sorted(load_labeled_eval(root/f'MedicalVQA_{mode}','validation'),key=lambda pair:pair[0].id)
        if len(cohort)!=expected:
            raise ValueError('the phase-A validation denominator changed')
        selected=random.Random(seed).sample(cohort,cfg['other_validation_questions'])
        fixed_eval[mode]=[item.id for item,_ in selected]
    for mode,train in [(origin,train1),(picked,train2)]:
        write_json(private/f'train_{mode}.json',train)
    write_json(private/'memory_candidates.json',candidates)
    write_json(private/'splits.json',{'eval_ids':fixed_eval})
    split_summary={'first_task':origin,'second_task':picked,'second_task_candidates':summaries,
                   'dermoscopy':{'train_questions':len(train1),'holdout_questions':len(hold1),
                                 'holdout_images':len(seen1),'training_overlap':0},
                   'assay_sizes':{k:len(v) for k,v in fixed_eval.items()},
                   'memory_candidates':len(candidates),'memory_image_overlap':0}
    write_json(out/'split_summary.json',split_summary)


def main():
    out=Path(os.environ['OUT'])
    cfg=json.loads((out/'protocol.json').read_text())
    prepare(out,cfg,Path(os.environ['OMNI_DATA']),Path(os.environ['REPLICATION_OUT']))


if __name__=='__main__':
    main()
