"""Pre-query action inputs paired with actual completed edge observations.

Records train candidate ordering. They never certify a connection or replace
the original directed geometry callback.
"""
from copy import deepcopy
from hashlib import sha256
import json

def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def action_snapshot(request,source,target,prediction,*,search_side,node_id,revision):
    """Call before the edge callback, including after contact-based revision."""
    from feedback_ranker import FEATURE_VERSION,encode_action
    features=dict(source_q7=deepcopy(list(source)),target_q7=deepcopy(list(target)),
        prediction={key:deepcopy(prediction[key])for key in ('q7','selected_constraint_jacobians')},
        **{key:deepcopy(request[key])for key in ('axis_limits','axis_resolution','axis_speeds')})
    encode_action(**features)
    physical={key:deepcopy(request[key])for key in ('profile_id','physical_scene','robot_id','tool_symbol')if key in request}
    query_context={key:deepcopy(request[key])for key in ('proposal_required_separation_m','air_speed_m_s')if key in request}
    group=dict(physical=physical,source_q7=features['source_q7'],target_q7=features['target_q7'],
        axis_limits=features['axis_limits'],axis_resolution=features['axis_resolution'],axis_speeds=features['axis_speeds'],
        declared_query_context=query_context)
    return dict(schema='observed_contact_action_feedback/v1',feature_version=FEATURE_VERSION,
        candidate_id=digest(dict(group=group,prediction=features['prediction'],search_side=search_side)),
        group_id=digest(group),features=features,physical=physical,declared_query_context=query_context,
        action=dict(search_side=search_side,node_id=node_id,kind=prediction['kind'],revision=revision),
        input_captured_before_edge_query=True)


def observed_action(snapshot,proof,*,pending):
    """Unknown/pending outcomes remain unlabelled, even if valid is false."""
    result=deepcopy(snapshot)
    known=not pending and type(proof.get('valid'))is bool
    result.update(stage='contact_action_learning_feedback',
        labels=dict(edge_valid=proof['valid']if known else None),label_mask=dict(edge_valid=known),
        outcome='pending'if not known else'valid_edge'if proof['valid']else'invalid_edge',
        observation=dict(proof_sha256=digest(proof),reason=proof.get('reason'),
            directed_query_order='source_to_candidate'),
        complete_connection_claimed=False)
    return result


def retain_action_feedback(records,event):
    """Keep a completed label across resumptions, not a later pending value."""
    key=event['candidate_id'];old=records.get(key)
    if old is not None and old['label_mask']['edge_valid']:
        if event['label_mask']['edge_valid']and old['labels']!=event['labels']:
            raise ValueError('Contradictory completed labels for the same physical action')
        return
    records[key]=deepcopy(event)


def training_rows(events):
    """Extract only observed labels; a later completion may resolve a pending row."""
    selected={};unknown=set()
    for event in events:
        if event.get('stage')!='contact_action_learning_feedback':continue
        key=event['candidate_id']
        if not event['label_mask']['edge_valid']:
            unknown.add(key);continue
        if key in selected and selected[key]['labels']!=event['labels']:
            raise ValueError('Contradictory completed labels for the same physical action')
        selected[key]=deepcopy(event)
    return list(selected.values()),dict(observed_actions=len(selected),
        unresolved_actions=len(unknown-set(selected)),features_only_from_before_query=True,
        unqueried_candidates_labelled=False)
