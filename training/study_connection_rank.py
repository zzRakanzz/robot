"""Replay the first-attempt network on an observed order without changing it."""
from glueplan.connection_rank import descriptors, rank
from bisect import bisect_left, bisect_right


def geometry_blend(history, trials):
    """Average empirical ranks of network score and both curve proximity measures.

    Reference distributions are frozen at each refit. Never scale with the
    next block of observations, later outcomes or full-station statistics.
    """
    previous = None
    for t in trials:
        n = t['fit_size']
        if n < 40 or (n-40)%31 or n >= len(history):
            raise ValueError('Invalid fit boundary')
        if n != previous:
            prefix = history[:n]
            scores = rank(prefix,{i:r[:3] for i,r in enumerate(prefix)})
            if len(scores)!=n:
                raise ValueError('Missing fitted model')
            reference = [sorted(scores.values()),sorted(-r[1] for r in prefix),
                         sorted(-r[2] for r in prefix)]
            previous = n
        values = [t['score'],-t['nearest'],-t['farthest']]
        net,near,far = [(bisect_left(ref,v)+bisect_right(ref,v))/(2*n)
                        for ref,v in zip(reference, values)]
        geometry = (near+far)/2
        yield dict(t,geometry=geometry,blend=(net+geometry)/2)


def replay(points, calls):
    history, seen, covered = [], set(), set()
    trials = []
    for step, row in enumerate(calls, 1):
        if row['call'] != step:
            raise ValueError('Need a contiguous run from call one')
        task = row['selected_task']
        after = set(row['covered_task_ids'])
        if len(after) != row['covered'] or not after.issubset(points):
            raise ValueError('Inconsistent covered set')
        if task is not None and task not in seen and row['layer']=='along':
            if task in covered:
                raise ValueError('First attempt already connected')
            vector = descriptors(points, covered, [task])[task]
            score = rank(history, {task:vector}).get(task)
            # Observe this result only after forecasting from the previous state.
            label = int(task in after)
            if score is not None:
                trials.append(dict(call=step, task=task, length=vector[0],
                                   nearest=vector[1], farthest=vector[2],
                                   score=score, label=label,
                                   fit_size=40+31*((len(history)-40)//31)))
            history.append([*vector,label])
            seen.add(task)
        covered = after
    return history, trials


def pair_counts(trials, key, *, same_fit=None):
    positive = [t for t in trials if t['label']]
    negative = [t for t in trials if not t['label']]
    total, correct = 0, 0.
    for a in positive:
        for b in negative:
            if same_fit is not None and (a['fit_size']==b['fit_size']) != same_fit:
                continue
            p,n = key(a),key(b)
            total += 1
            correct += 1. if p>n else .5 if p==n else 0.
    return correct,total


def auc(trials, key):
    correct,total = pair_counts(trials,key)
    return correct/total if total else None
