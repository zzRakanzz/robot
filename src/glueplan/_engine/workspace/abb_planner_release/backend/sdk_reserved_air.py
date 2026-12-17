"""Time-label search over retained gun-off geometry against a reserved clock."""
from heapq import heappop,heappush
from math import isfinite


def retime_reserved_air_path(node_time_s,delay_levels_s,goal_delays_s,*,
        check_motion,check_hold,stop=lambda:False):
    """Find an earliest sampled-clear arrival without changing the joint path.

    Labels are (actual source-node index, accumulated extra waiting). Motion
    keeps its original duration; waiting is allowed at any actual node. The
    caller checks motion and holds against peers at their absolute times.
    Checks are rejection/proposal evidence, never a full-execution receipt.
    """
    times=list(node_time_s);levels=sorted(set([0.,*delay_levels_s,*goal_delays_s]))
    goals=set(goal_delays_s)
    if not times or times[0]!=0 or any(not isfinite(t)for t in times):
        raise ValueError('Finite relative node times beginning at zero required')
    if any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('Retained motion times must increase')
    if any(not isfinite(t)or t<0 for t in levels):raise ValueError('Finite nonnegative extra waits required')
    if not goals:return dict(status='no_processing_window',full_execution_verified=False)
    maximum=max(goals);levels=[t for t in levels if t<=maximum]
    def priority(node,level):
        # Every accepted endpoint must lie in a checked processing window.
        # Its earliest possible finish is an admissible lower bound; progress
        # breaks equal bounds instead of expanding every early waiting label.
        finish=times[-1]+min(g for g in goals if g>=levels[level])
        return(finish,-node,-level,node,level)
    queue=[priority(0,0)];seen={(0,0)};previous={};checks=0
    while queue:
        if stop():return dict(status='retiming_pending',checked_transitions=checks,full_execution_verified=False)
        *_,node,level=heappop(queue);extra=levels[level]
        if node==len(times)-1 and extra in goals:
            waits={};at=(node,level)
            while at!=(0,0):
                before,kind=previous[at]
                if kind=='wait':waits[before[0]]=waits.get(before[0],0.)+levels[at[1]]-levels[before[1]]
                at=before
            return dict(status='air_retiming_samples_clear',added_node_waits_s=waits,
                delay_s=extra,arrival_relative_s=times[-1]+extra,
                checked_transitions=checks,full_execution_verified=False)
        options=[]
        if node+1<len(times):options.append(((node+1,level),'motion'))
        if level+1<len(levels):options.append(((node,level+1),'wait'))
        for target,kind in options:
            if target in seen:continue
            if stop():return dict(status='retiming_pending',checked_transitions=checks,full_execution_verified=False)
            answer=(check_motion(node,extra)if kind=='motion'else
                check_hold(node,extra,levels[level+1]))
            checks+=1
            if answer!='clear':
                if answer!='conflict':return dict(status='retiming_pending',checked_transitions=checks,full_execution_verified=False)
                continue
            seen.add(target);previous[target]=((node,level),kind)
            heappush(queue,priority(*target))
    return dict(status='no_retiming_on_checked_labels',checked_transitions=checks,
        delay_levels_s=levels,full_execution_verified=False)
