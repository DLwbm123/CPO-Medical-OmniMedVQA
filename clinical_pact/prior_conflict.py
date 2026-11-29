"""Freeze evaluation questions whose black-image shared-start prediction is wrong."""
import json
import os
from pathlib import Path

from .data import load_split
from .scoring import normalize
from .score_retained_checkpoints import write_json
from .v3_memory import TASKS
from .v31_step0 import LABELS, binary_metrics


def freeze(out,root,step0,config):
    import numpy as np

    paths=step0/'private'
    reference=json.loads((paths/'medbook_start.json').read_text())
    manifest, aggregate = {}, {}
    for task in config['tasks']:
        rows=[x for x in load_split(root/'data/prepared'/TASKS[task],'validation') if normalize(x['answer']) in LABELS]
        ids=[str(row['id']) for row in rows]
        gold=[LABELS.index(normalize(row['answer'])) for row in rows]
        cached=reference[task]
        if gold!=cached['gold'] or len(set(ids))!=len(ids):
            raise ValueError('black-image reference no longer aligns to the frozen validation order')
        golds=np.asarray(gold)
        indices=np.where(np.asarray(cached['black']).argmax(axis=1)!=golds)[0]
        labels=golds[indices]
        counts={'n':len(indices),'yes_n':int((labels==0).sum()),'no_n':int((labels==1).sum())}
        if not counts['yes_n'] or not counts['no_n']:
            raise ValueError('prior-conflict balanced accuracy requires both classes')
        manifest[task]={'ids':[ids[int(i)] for i in indices],**counts}
        checkpoints={}
        for f in sorted(paths.glob('*.json')):
            data=json.loads(f.read_text())[task]
            if data['gold']!=gold:
                raise ValueError('historical real-image scores do not align to the cohort')
            acc=binary_metrics(np.asarray(data['real'])[indices],labels)
            checkpoints[f.stem]={k:acc[k] for k in ('n','yes_n','no_n','yes_recall','no_recall','balanced_accuracy')}
        aggregate[task]={'counts':counts,'checkpoints':checkpoints}
    private=out/'private'
    private.mkdir(exist_ok=True,mode=0o700)
    frozen=private/'prior_conflict_protocol.json'
    if frozen.exists():
        raise FileExistsError('the frozen prior-conflict manifest is immutable')
    write_json(frozen,{'definition':config,'tasks':manifest})
    write_json(out/'prior_conflict_reference_result.json',aggregate)


def main():
    out,root,step0=(Path(os.environ[k]) for k in ('OUT','ROOT','V31_STEP0_OUT'))
    cfg=json.loads((out/'v31_amendment_after_overnight.json').read_text())
    freeze(out,root,step0,cfg['step2']['prior_conflict'])


if __name__=='__main__':
    main()
