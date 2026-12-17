"""Move gun-off reservation slack to a measured conflict, preserving later work."""
from copy import deepcopy


def probe_local_release(witness, yielding_robot, peer_robot, state_at, oracle, *,
                        end_s, quantum_s=.025, on_probe=None):
    """Bracket a peer's first observed clearance of the frozen conflict pose.

    The resulting time proposes a wait, never certifies resumed motion. The
    complete changed trajectory still needs the ordinary all-pair check.
    """
    side='a' if witness['robot_a']==yielding_robot else 'b'
    frozen=witness['state_'+side];at=witness['time_s']
    if end_s<=at:return None
    count=0
    def query(t):
        nonlocal count
        peer=state_at(peer_robot,t)
        a,b=sorted((yielding_robot,peer_robot))
        sa,sb=(frozen,peer) if a==yielding_robot else (peer,frozen)
        answer=oracle(a,sa,b,sb);count+=1
        if on_probe:on_probe(t,a,sa,b,sb,answer)
        return answer['status']
    lower=at;step=quantum_s;upper=None
    for _ in range(16):
        t=min(end_s,at+step)
        status=query(t)
        if status=='clear':upper=t;break
        if status!='conflict' or t>=end_s:return None
        lower=t;step*=2
    if upper is None:return None
    for _ in range(6):
        if upper-lower<=quantum_s/4:break
        t=(lower+upper)/2;status=query(t)
        if status=='clear':upper=t
        elif status=='conflict':lower=t
        else:break
    return dict(conflict_time_s=at,observed_clear_time_s=upper,
        bracket_s=[lower,upper],pair_queries=count,
        frozen_robot_id=yielding_robot,reserved_robot_id=peer_robot,
        full_motion_verification_required=True)


def exchange_future_wait(events, waits, robot, *, after_s, before_s, amount_s):
    """Withdraw later gun-off waits before a target, without extending its time.

    Returns the changed wait map and its source nodes, or None if there is
    insufficient existing credit. Initial release and process holds are never
    used as credit. No new wait is inserted here.
    """
    nodes={}
    for e in events:
        if(e['robot_id']==robot and e['event_code']=='WAIT_START' and
           'air_source_node_index'in e and not e['glue_on'] and
           after_s<e['time_s']<before_s):
            key=e['air_owner_id'],str(e['air_source_node_index'])
            available=waits.get(robot,{}).get(key[0],{}).get(key[1],0.)
            if available>0:nodes.setdefault(key,(e['time_s'],available))
    if sum(v[1]for v in nodes.values())<amount_s-1e-9:return None
    changed=deepcopy(waits);remaining=amount_s;sources=[]
    for (owner,index),(time,available) in sorted(nodes.items(),key=lambda row:row[1][0]):
        take=min(remaining,available)
        changed[robot][owner][index]=max(0.,available-take)
        sources.append(dict(air_owner_id=owner,air_source_node_index=int(index),
                            original_wait_start_s=time,withdrawn_wait_s=take))
        remaining-=take
        if remaining<=1e-9:break
    return dict(air_node_waits_s=changed,withdrawn_wait_s=amount_s,source_nodes=sources)
