from itertools import permutations
from math import fsum, inf
from pathlib import Path
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import glueplan

BACKEND=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(BACKEND),*sys.path]):
    from sdk_suffix_milp import solve_suffixes
    from sdk_tail_order import _routes


def graph(first,n):
    # Binary weights make each complete walk's duration unique.
    edges = [(i,j) for i in range(first,n+1) for j in range(first,n+1)
             if i != j+1 and (i,j) != (first,n)]
    return {e:(2**k, (3*k+1)%7, None) for k,e in enumerate(edges)}


def exhaustive(routes,first,n,*,time_limit=inf,rail_limit=inf,precedences=()):
    answers=[]
    for order in permutations(range(first,n)):
        sequence=tuple(range(first))+order
        if any(sequence.index(a)>=sequence.index(b) for a,b in precedences):
            continue
        stops=[first]+[k+1 for k in order]
        walk=list(zip(stops,(*order,n)))
        if not all(e in routes for e in walk):
            continue
        total=fsum(routes[e][0] for e in walk)
        rail=fsum(routes[e][1] for e in walk)
        if total < time_limit-1e-8 and rail <= rail_limit+1e-9:
            answers.append((total,rail,order))
    return sorted(answers)


class SuffixMILPTest(unittest.TestCase):
    def test_subtour_cuts_connect_cheaper_isolated_loop(self):
        # Without a connectivity cut, 0 -> 0 -> exit can leave tasks 1 and 2
        # in a separate cycle. The only through route costs 12, not 4.
        routes={e:(1.,.2,None) for e in [(0,0),(1,3),(2,2),(3,1)]}
        self.assertEqual(solve_suffixes(routes,0,3,inf,inf,inf),[])
        routes.update({(1,1):(5.,.2,None),(3,3):(5.,.2,None)})
        self.assertEqual(solve_suffixes(routes,0,3,inf,inf,inf),[(12.,.8,(0,1,2))])

    def test_against_all_permutations_and_single_result(self):
        routes=graph(2,6)
        routes[0,6]=(0.,0.,None)
        routes[2,6]=(0.,0.,None)
        routes[4,3]=(0.,0.,None)
        reference=exhaustive(routes,2,6)
        options=solve_suffixes(routes,2,6,inf,inf,inf,keep=8)
        self.assertEqual(options,reference[:8])
        self.assertEqual(solve_suffixes(routes,2,6,inf,inf,inf,keep=1),reference[:1])
        self.assertEqual(len({row[-1] for row in options}),8)

    def test_prior_orders_and_resource_limits(self):
        routes=graph(1,5)
        all_orders=exhaustive(routes,1,5)
        time_limit=all_orders[18][0]
        rail_limit=sorted(x[1] for x in all_orders)[14]
        valid=exhaustive(routes,1,5,time_limit=time_limit,rail_limit=rail_limit)
        self.assertGreater(len(valid),2)
        choices=solve_suffixes(routes,1,5,time_limit,rail_limit,inf,
                               prior=[valid[0][2],valid[2][2]],keep=99)
        self.assertEqual(choices,valid[1:2]+valid[3:])
        self.assertEqual(solve_suffixes(routes,1,5,all_orders[0][0],inf,inf),[])

    def test_order_constraints_and_frozen_prefix(self):
        routes=graph(2,6)
        prec=[(1,4),(5,3),(3,2)]
        self.assertEqual(solve_suffixes(routes,2,6,inf,inf,inf,precedences=prec,keep=10),
                         exhaustive(routes,2,6,precedences=prec))
        for impossible in ([(3,4),(4,3)],[(2,0)],[(1,0)]):
            self.assertEqual(solve_suffixes(routes,2,6,inf,inf,inf,precedences=impossible),[])

    def test_existing_directed_path_graph(self):
        # Fixed start to three process entries, then back to fixed exit.
        def path(*indices):
            return dict(time_s=list(range(len(indices))),q7=[[i]*7 for i in indices],
                        glue_on=False,tool_symbol='T')
        paths=[path(0,1,2),path(3,1,4),path(5,1,6),path(7,1,0)]
        routes=_routes(paths,0,inf)
        actual=solve_suffixes(routes,0,3,inf,inf,inf,keep=10)
        self.assertEqual(actual,exhaustive(routes,0,3))
        self.assertEqual(len(actual),6)

    def test_short_or_missing_paths_and_input_integrity(self):
        routes={(3,3):(.25,0.,None),(4,4):(.125,0.,None)}
        copy=dict(routes)
        self.assertEqual(solve_suffixes(routes,3,4,1.,0.,inf),[(.375,0.,(3,))])
        self.assertEqual(solve_suffixes(routes,3,5,inf,inf,inf),[])
        self.assertEqual(solve_suffixes(routes,4,4,inf,inf,inf),[])
        self.assertEqual(routes,copy)

    def test_expired_deadline_never_calls_solver(self):
        with patch('scipy.optimize.milp') as optimizer:
            self.assertEqual(solve_suffixes(graph(0,3),0,3,inf,inf,perf_counter()-1.),[])
            optimizer.assert_not_called()

    def test_cost_validation(self):
        routes=graph(0,2)
        routes[0,0]=(float('nan'),0.,None)
        with self.assertRaises(ValueError):
            solve_suffixes(routes,0,2,inf,inf,inf)
