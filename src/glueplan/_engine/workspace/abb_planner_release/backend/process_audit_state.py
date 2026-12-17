from process_audit_interpretation import *
from process_audit_interpretation import catalog_projection as _interpretation_projection
from copy import deepcopy
def catalog_projection(state,max_anomalies_per_seam=32):
    out=_interpretation_projection(state,max_anomalies_per_seam)
    rs=deepcopy(state['route_simulation']);out['route_simulation']=rs
    out['route_simulation_enabled']=True;out['process_enforced']=False
    out['summary'].update(route_verified=len(rs['verified_seam_ids']),route_active=rs['active_count'],route_pending=len(rs['pending_seam_ids']),closed_door_deferred=rs['deferred_count'],process_enforced=False)
    for sid,s in out['seams'].items():
        s['route_status']='route_verified' if sid in rs['verified_seam_ids'] else 'route_pending'
        s['route_simulation_eligible']=sid in rs['verified_seam_ids']
    return out
