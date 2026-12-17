"""Export observed contact-action feedback without CAD, GUI or training imports."""
from copy import deepcopy
from pathlib import Path
from hashlib import sha256
import json
from ._engine.workspace.abb_planner_release.backend.contact_learning_feedback import training_rows


def export_contact_action_feedback(driver,*,destination,case_id,split=None):
    """Export one numerical connection driver's actual action observations.

    This is not a trajectory export. case_id identifies a complete glue task
    or transfer case. One export uses one whole-case split, never random local
    states. Without split the observations remain unpartitioned.
    """
    if driver.get('schema')!='reverse_multifront_component_feedback/v1':
        raise ValueError('A current numerical connection driver result is required')
    if not isinstance(case_id,str)or not case_id.strip():
        raise ValueError('An explicit complete-case identity is required')
    if split is not None and split not in ('train','validation','evaluation','excluded'):
        raise ValueError('An explicit whole-case split is required')
    binding=driver['binding'];events=driver['learning_feedback']
    rows,summary=training_rows(events)
    for row in rows:
        if any(row['physical'].get(k)!=binding[k]for k in ('profile_id','physical_scene','robot_id','tool_symbol')):
            raise ValueError('Learning observation belongs to a different physical driver binding')
    for row in rows:
        row['case_id']=case_id
        if split is not None:row['split']=split
    folder=Path(destination).resolve();folder.mkdir(parents=True,exist_ok=False)
    path=folder/'contact_actions.jsonl'
    with path.open('x',encoding='utf-8')as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    digest=lambda x:sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    manifest=dict(schema='observed_contact_action_export/v1',**summary,
        driver_binding=deepcopy(binding),driver_binding_sha256=digest(binding),
        feedback_sha256=digest(events),dataset_sha256=sha256(path.read_bytes()).hexdigest(),
        file=path.name,groups=len({r['group_id']for r in rows}),case_id=case_id,whole_case_split=split,
        training_splits_supplied=split is not None,
        new_geometry_queries=0,complete_route_or_common_clock_claimed=False,
        scope='Only checked local contact-action edges in this numerical driver; unqueried candidates and pending outcomes are not labels.')
    (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf-8')
    return dict(manifest,export_directory=str(folder),path=str(path))


__all__=['export_contact_action_feedback']
