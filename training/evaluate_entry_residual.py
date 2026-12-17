"""Replay a fixed entry ranking model against later search observations without fitting."""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import numpy as np
from train_entry_progress import encode, scores


def rank(rows, weights):
    features = np.stack([encode(r['features']) for r in rows])
    x = np.delete(features, features.shape[1]-8, axis=1)
    z = (x-weights['mean']) / weights['scale']
    hidden = np.tanh(z @ weights['0.weight'].T + weights['0.bias'])
    output = hidden @ weights['2.weight'].T + weights['2.bias']
    distance = np.array([np.linalg.norm(r['features']['displacement']) for r in rows])
    baseline = np.log((weights['center']+.0015)/(distance+.0015))
    return -distance, baseline + np.log(2.) * np.tanh(output[:,0])


def groups(original, current):
    tasks = {}
    families = {}
    for r in original+current:
        for mapping,field in ((tasks,'task'),(families,'group')):
            if mapping.setdefault(r[field],r['split']) != r['split']:
                raise ValueError('overlap or changed split for '+field)
        if r['event'] not in ('entry_complete','search_pending','geometry_guided_failure'):
            raise ValueError('unknown event')
    known = {r['group'] for r in original}
    seen = {r['task'] for r in original}
    later = [r for r in current if r['split']=='evaluation']
    return dict(initial=[r for r in original if r['split']=='evaluation'], expanded=later,
                unseen=[r for r in later if r['group'] not in known and r['task'] not in seen])


def evaluate(original, current, directory):
    def load(path):
        raw = path.read_bytes()
        return [json.loads(line) for line in raw.splitlines()],sha256(raw).hexdigest()
    initial, old_hash = load(original)
    later, new_hash = load(current)
    manifest = json.loads((directory/'report.json').read_text('utf8'))
    if manifest['data_sha256'] != old_hash:
        raise ValueError('Training dataset differs from the fitted model report')
    path = directory/'residual.npz'
    report = dict(original_sha256=old_hash,current_sha256=new_hash,
                  weights_sha256=sha256(path.read_bytes()).hexdigest(),splits={})
    with np.load(path,allow_pickle=False) as model:
        for name, rows in groups(initial,later).items():
            metric=dict(tasks=len({r['task'] for r in rows}),counts=Counter(r['event'] for r in rows))
            if rows:
                distance, prediction = rank(rows,model)
                metric.update(distance=scores(rows,distance),residual=scores(rows,prediction))
            report['splits'][name] = metric
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('original','current','model_dir'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    print(json.dumps(evaluate(args.original,args.current,args.model_dir),allow_nan=False,indent=2))
