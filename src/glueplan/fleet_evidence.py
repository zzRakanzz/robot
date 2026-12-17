"""Match a static review to the exact station, command paths and limits."""
from hashlib import sha256
import json


def connection_scope(station_identity, transfers, constraints):
    if not station_identity or not constraints or not transfers:
        raise ValueError('Missing station, constraints or paths')
    ids=[item['proposal_id'] for item in transfers]
    if len(set(ids))!=len(ids):
        raise ValueError('Ambiguous connection identifiers')
    payload=json.dumps([station_identity,constraints,transfers],sort_keys=True,
                       separators=(',',':'),allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def match_connections(chains, transfers, station_identity, constraints, evidence):
    """Return a fresh candidate report. No peer verification is inherited."""
    scope=connection_scope(station_identity,transfers,constraints)
    if evidence.get('scope')!=scope:
        raise ValueError('Different review inputs')
    ids={x['proposal_id']:x['robot_id'] for x in transfers}
    rows=evidence['records']
    if len({v['proposal'] for v in rows})!=len(rows):
        raise ValueError('Duplicated evidence')
    certified=set()
    for row in rows:
        key=row['proposal']
        if key not in ids or ids[key]!=row['robot']:
            raise ValueError('Different robot or motion')
        if (row['static_pass'] is True and row['failure'] is None
                and row['samples']>0 and row['minimum_m']>=constraints['margin_m']):
            certified.add(key)
    pending=[x for x in chains['pending_connections'] if x not in certified]
    return dict(chains,pending_connections=pending,joint_verified=False,
                static_review_scope=scope)
