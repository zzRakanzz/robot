"""Validation-guided augmentation of a closed-gun seven-axis experience graph."""
from dataclasses import dataclass
from heapq import heappop, heappush
from math import sqrt
from time import perf_counter

from verifier import signature, state


@dataclass
class GraphEdge:
    first: int
    second: int
    cost: float
    status: str = 'unknown'


class ExperienceGraph:
    """A finite graph whose accepted route edges retain verification evidence."""
    def __init__(self, bounds, weights, verify_edge, *, static_closed_gun_geometry=False):
        if len(bounds)!=7 or len(weights)!=7 or any(w<=0 for w in weights):
            raise ValueError('Seven-axis limits and positive metric weights required')
        self.bounds = tuple(tuple(map(float,b)) for b in bounds)
        self.weights = tuple(map(float,weights))
        self.verify_edge = verify_edge
        if static_closed_gun_geometry is not True:
            raise ValueError('Undirected experience edges require a static closed-gun oracle')
        self.nodes = []
        self.lookup = {}
        self.edges = {}
        self.certificates = {}
        self.failed_regions = []
        self.log = []

    def metric(self, first, second):
        return sqrt(sum(((a-b)*w)**2 for a,b,w in zip(first,second,self.weights)))

    def add_node(self, values):
        q = state(values)
        if any(not lo-1e-12<=v<=hi+1e-12 for v,(lo,hi) in zip(q,self.bounds)):
            raise ValueError('Graph node violates a configured axis limit')
        if q not in self.lookup:
            self.lookup[q] = len(self.nodes)
            self.nodes.append(q)
        return self.lookup[q]

    def add_edge(self, first, second):
        if first==second:
            return
        key = tuple(sorted((first,second)))
        if key not in self.edges:
            self.edges[key] = GraphEdge(*key,self.metric(self.nodes[first],self.nodes[second]))

    def shortest(self, start, goal):
        adjacency = {i:[] for i in range(len(self.nodes))}
        for key,edge in self.edges.items():
            if edge.status in ('failed','unresolved'):
                continue
            a,b = key
            adjacency[a].append((b,edge.cost))
            adjacency[b].append((a,edge.cost))
        best, parent = {start:0.}, {}
        heap = [(0.,start)]
        while heap:
            cost,node = heappop(heap)
            if cost>best[node]+1e-12:
                continue
            if node==goal:
                route = [node]
                while node in parent:
                    node = parent[node]
                    route.append(node)
                return route[::-1]
            for other,weight in adjacency[node]:
                value = cost+weight
                if value < best.get(other,float('inf')):
                    best[other] = value
                    parent[other] = node
                    heappush(heap,(value,other))
        return None

    def augment(self, edge, witness, radii=(.02,.05,.10), active_axes=None):
        """Propose side steps around a witnessed failing interpolation location.

        Failure evidence rejects only the queried edge. Nearby proposals remain
        unknown until checked. No free-space ball is inferred from a failed pose.
        """
        a,b = self.nodes[edge.first],self.nodes[edge.second]
        axes = tuple(range(7)) if active_axes is None else tuple(active_axes)
        if any(axis not in range(7) for axis in axes):
            raise ValueError('Unknown joint influence index')
        alpha = min(.8,max(.2,witness.alpha if witness else .5))
        seeds = []
        for radius in radii:
            for axis in axes:
                for sign in (-1.,1.):
                    offset = sign*radius/self.weights[axis]
                    u,v = [],[]
                    for k,(lo,hi) in enumerate(self.bounds):
                        delta = b[k]-a[k]
                        shift = offset if k==axis else 0.
                        u.append(min(hi,max(lo,a[k]+max(0.,alpha-.2)*delta+shift)))
                        v.append(min(hi,max(lo,a[k]+min(1.,alpha+.2)*delta+shift)))
                    left,right = self.add_node(u),self.add_node(v)
                    self.add_edge(edge.first,left)
                    self.add_edge(left,right)
                    self.add_edge(right,edge.second)
                    seeds.append((left,right))
        self.log.append(dict(action='local_graph_augmentation',failed_edge=[edge.first,edge.second],
                             witness=witness.__dict__ if witness else None,
                             axes=axes,radii=radii,proposals=len(seeds)))

    def connect(self, start, goal, *, max_checks=150, time_limit_s=20., repair=True,
                active_axes=None):
        began = perf_counter()
        first,last = self.add_node(start),self.add_node(goal)
        if first==last:
            verdict = self.verify_edge(self.nodes[first],self.nodes[last])
            return dict(status='verified_graph_route' if verdict.accepted else verdict.status,
                        q=[self.nodes[first]] if verdict.accepted else None,
                        edge_certificates=[verdict.to_dict()],checks=1,
                        continuous_certified=verdict.status=='certified_safe')
        self.add_edge(first,last)
        checks = 0
        while True:
            route = self.shortest(first,last)
            if route is None:
                break
            unknown = [tuple(sorted((a,b))) for a,b in zip(route,route[1:])
                       if self.edges[tuple(sorted((a,b)))].status=='unknown']
            if not unknown:
                if not all(self.certificates[tuple(sorted((a,b)))].accepted
                           for a,b in zip(route,route[1:])):
                    raise RuntimeError('An unaccepted edge reached a verified route')
                return dict(status='verified_graph_route',q=[self.nodes[i] for i in route],
                            edge_certificates=[self.certificates[tuple(sorted((a,b)))].to_dict()
                                               for a,b in zip(route,route[1:])],
                            checks=checks,elapsed_s=perf_counter()-began,
                            continuous_certified=all(self.certificates[tuple(sorted((a,b)))].status=='certified_safe'
                                                     for a,b in zip(route,route[1:])),
                            graph_signature=signature(dict(nodes=self.nodes,bounds=self.bounds)),
                            trace=self.log)
            # Assemble an already verified path even when the final query
            # exhausted the budget; no extra geometry query is needed.
            if checks>=max_checks or perf_counter()-began>=time_limit_s:
                break
            # Longer unresolved edges are checked first on the shortest route.
            key = max(unknown,key=lambda item:self.edges[item].cost)
            edge = self.edges[key]
            result = self.verify_edge(self.nodes[edge.first],self.nodes[edge.second])
            if result.status not in ('certified_safe','sampled_pass','failed','unresolved'):
                raise ValueError('Geometry oracle returned a nonstandard status')
            checks += 1
            edge.status = result.status
            self.certificates[key] = result
            self.log.append(dict(action='edge_validation',edge=key,status=result.status,
                                 witness=result.witness.__dict__ if result.witness else None,
                                 query_count=result.query_count))
            if result.status=='failed':
                self.failed_regions.append(result.witness)
                if repair:
                    self.augment(edge,result.witness,active_axes=active_axes)
        return dict(status='search_budget_or_current_graph_exhausted',q=None,checks=checks,
                    elapsed_s=perf_counter()-began,trace=self.log,
                    global_infeasibility_proven=False)


def process_cycle(process_q, anchor_index, closed_gun_connector):
    """Compose an original-order dispensing cycle via any verified path anchor.

    Callers must check geometry and limits for the same robot/tool, preserve the
    common park convention, then independently audit the resulting joint clock.
    """
    curve = [state(q) for q in process_q]
    beta = [state(q) for q in closed_gun_connector]
    if not curve or not beta or not 0<=anchor_index<len(curve) or beta[-1]!=curve[anchor_index]:
        raise ValueError('Connector must end at the selected along-process configuration')
    entry = beta+curve[:anchor_index][::-1]
    exit_path = curve[anchor_index:][::-1]+beta[:-1][::-1]
    if entry[-1]!=curve[0] or exit_path[0]!=curve[-1] or exit_path[-1]!=beta[0]:
        raise RuntimeError('Cycle endpoints do not match')
    return dict(approach=entry,dispense=curve,exit=exit_path,
                anchor_index=anchor_index,gun_on_phase='dispense')


def dual_anchor_cycle(process_q, entry_anchor, entry_connector, exit_anchor, exit_connector):
    """Lift two independently reached process anchors into a full directed cycle.

    Both connectors run park->anchor. Entry and exit anchors may differ. The
    dispensing phase contains the original process states exactly once in
    source order. Reverse process traversal belongs only to the closed-gun
    approach or exit. The common-time verifier must audit moving peers again.
    """
    curve = [state(q) for q in process_q]
    entry = [state(q) for q in entry_connector]
    exit_path = [state(q) for q in exit_connector]
    if (not curve or not entry or not exit_path
            or not 0<=entry_anchor<len(curve) or not 0<=exit_anchor<len(curve)
            or entry[-1]!=curve[entry_anchor] or exit_path[-1]!=curve[exit_anchor]
            or entry[0]!=exit_path[0]):
        raise ValueError('Compatible park and process-anchor endpoints are required')
    return dict(approach=entry+curve[:entry_anchor][::-1],
                dispense=curve,
                exit=curve[exit_anchor:][::-1]+exit_path[:-1][::-1],
                entry_anchor=entry_anchor,exit_anchor=exit_anchor,
                process_state_order=list(range(len(curve))),gun_on_phase='dispense')
