import unittest
import numpy as np
from glueplan.entry_transfer import transfer_sites
from glueplan.entry_transfer import return_splices
from glueplan.entry_transfer import merge_dry_returns
from glueplan.entry_transfer import opposite_entry_seed
from glueplan.entry_transfer import rank_entry_modes
from glueplan.reservation_alignment import fit_idle_slot


class TransferRanking(unittest.TestCase):
    def test_curve_seed_uneven_spacing(self):
        from glueplan.entry_transfer import transfer_curve_seed
        source = [[0,0,0],[.01,0,0],[.1,0,0]]
        target = [[0,.01,0],[.05,.01,0],[.1,.01,0]]
        q, gap=transfer_curve_seed(source,[[0],[1],[10]],target)
        np.testing.assert_allclose(q[:,0],[0,5,10])
        self.assertAlmostEqual(gap,.01)

    def test_only_donor_reverses(self):
        from glueplan.entry_transfer import transfer_curve_seed
        target=self.curve[::-1].copy()
        q, gap=transfer_curve_seed(self.curve,[[.1],[.3]],target,reverse_seed=True)
        self.assertEqual(gap,0.)
        np.testing.assert_array_equal(target,self.curve[::-1])
        np.testing.assert_allclose(q[:,0],[.3,.1])

    def test_do_not_collapse_turn_in_place(self):
        from glueplan.entry_transfer import transfer_curve_seed
        with self.assertRaises(ValueError):
            transfer_curve_seed(self.curve[[0,0,1]],[[0],[.1],[.2]],self.curve)

    def test_repair_intermediate_only(self):
        from glueplan.entry_transfer import repair_trace
        x = np.linspace(0, .1, 101)
        pts = np.column_stack([x, x*0, x*0])
        q = np.column_stack([x, x*0])
        def project(poses, points):
            poses[:,0] = points[:,0]
            return poses
        def blocked(i, pose):
            return 41 <= i <= 43 and pose[1] < .05
        recovered, history = repair_trace(
            pts, q, blocked=blocked, project=project, step_m=.02,
            propose=lambda i,a:[[.1,.1]], spans_m=(.02,))
        self.assertEqual(history, [dict(sample=42,radius_m=.02,removed=3)])
        np.testing.assert_array_equal(recovered[:,0], x)
        np.testing.assert_array_equal(q[:,1],0)
        np.testing.assert_array_equal(recovered[[0,-1]],q[[0,-1]])
        self.assertFalse(any(blocked(i,v) for i,v in enumerate(recovered)))

    def test_repair_rejects_new_contact(self):
        from glueplan.entry_transfer import repair_trace
        q = np.zeros((len(self.curve),2))
        result, changes = repair_trace(self.curve,q,blocked=lambda i,v:
            (i==0 and v[1]<.1) or (i>0 and v[1]>.02),
            propose=lambda i,v:[[0.,.2]],project=lambda v,p:v,spans_m=(.4,))
        self.assertIsNone(result)
        self.assertFalse(changes)

    def test_repair_unresolved_at_limit(self):
        from glueplan.entry_transfer import repair_trace
        result, changes = repair_trace(self.curve,np.zeros((len(self.curve),2)),
            blocked=lambda i,v:True,propose=lambda i,v:[],
            project=lambda v,p:v,rounds=0)
        self.assertIsNone(result)
        self.assertFalse(changes)

    def test_repair_bad_span(self):
        from glueplan.entry_transfer import repair_trace
        with self.assertRaises(ValueError):
            repair_trace(self.curve,np.zeros((len(self.curve),2)),blocked=None,
                         project=None,propose=None,spans_m=(0.,))

    def setUp(self):
        self.curve = np.array([[0.,0.,0.],[.1,0.,0.]])
        self.bank = {(r,t):np.array([[-.1,0.,0.],[0.,.1,0.],[.2,0.,0.]])
                     for r in ('front','rear','across') for t in ('A','B')}
        self.advice = dict(preference_probabilities={'A':.01, 'B':.99},
            relative_strategy_by_tool={t:{side:dict(cos=1.,log_ratio=0.)
                for side in ('approach','retreat')} for t in ('A','B')})

    def test_ranker_does_not_remove_robots_or_outlets(self):
        ranked=transfer_sites(self.curve,self.bank,self.advice)
        self.assertEqual(set(self.bank),{(r,t) for _,r,t,_,_ in ranked})
        self.assertEqual(ranked[0][2],'B')
        self.assertEqual(len(ranked),36)

    def test_motion_sign_uses_execution_order(self):
        ranked=transfer_sites(self.curve,self.bank,self.advice)
        for k,j in ((0,0),(1,2)):
            self.assertEqual(next(i for _,_,_,s,i in ranked if s==k),j)

    def test_scale_and_translation(self):
        one=transfer_sites(self.curve,self.bank,self.advice)
        two=transfer_sites(self.curve*2+1,{k:p*2+1 for k,p in self.bank.items()},self.advice)
        key=lambda t:t[1:]
        self.assertEqual(set(map(key,one)),set(map(key,two)))
        for a,b in zip(sorted(one,key=key),sorted(two,key=key)):
            self.assertAlmostEqual(a[0],b[0])

    def test_repeated_endpoints_and_exact_anchor(self):
        p=np.repeat(self.curve,2,axis=0)
        rows=transfer_sites(p,{('arm','A'):self.curve},self.advice,neighbors=1)
        self.assertTrue(all(np.isfinite(row[0]) for row in rows))

    def test_degenerate_source(self):
        with self.assertRaises(ValueError):
            transfer_sites(np.zeros((2,3)),self.bank,self.advice)

    def test_geometry_baseline_keeps_identical_proposal_set(self):
        full=transfer_sites(self.curve,self.bank,self.advice)
        plain=transfer_sites(self.curve,self.bank,None)
        self.assertEqual({row[1:] for row in full},{row[1:] for row in plain})
        for cost,robot,tool,k,j in plain:
            self.assertAlmostEqual(cost,np.linalg.norm(self.curve[k]-self.bank[robot,tool][j])/.1)

    def test_return_with_different_rail_rejected(self):
        q=np.array([[0.,0.],[1.,2.],[1.,3.],[1.,2.],[0.,0.]])
        self.assertEqual(return_splices([[0.,2.],[1.,2.]], [True,False], q,1),[])
        self.assertEqual(return_splices([[0.,2.],[1.,2.]], [True,True], q,1),[(1,1,3)])
        q[3,0]+=.002
        with self.assertRaises(ValueError):
            return_splices([[1.,2.]], [True], q,1)

    def test_longest_shared_motion_first(self):
        q=np.array([[0.],[1.],[2.],[1.],[0.]])
        self.assertEqual(return_splices(q[:2],[True,True],q,1),[(1,1,3),(0,0,4)])

    def test_recheck_only_at_observed_conflict(self):
        result=fit_idle_slot([0.,.5,1.],lambda t:('peer',.2)if t==0. else None,
                             lambda t,s,u:s=='peer' and u==.2 and t==.5)
        self.assertEqual(result['tested'],[0.,1.])
        self.assertEqual(result['skipped'],[(.5,'peer',.2)])
        self.assertEqual(result['start'],1.)

    def test_no_time_found(self):
        result=fit_idle_slot([0.,1.],lambda t:('peer',.2),lambda *args:False)
        self.assertIsNone(result['start'])
        self.assertEqual(result['tested'],[0.,1.])


class EntryModeTests(unittest.TestCase):
    def test_prior_selects_between_nearby_modes(self):
        rows = [('a','u',1,.016), ('a','v',2,.050),
                ('a','v',3,.020), ('b','v',4,.080)]
        self.assertEqual([v[-1] for v in rank_entry_modes(rows)], [1,3,4])
        guided = rank_entry_modes(rows, {'u':.1, 'v':.9})
        self.assertEqual([v[-1] for v in guided], [3,1,4])
        self.assertAlmostEqual(guided[0][0], .023)

    def test_unchanged_reachability_and_invalid_prior(self):
        rows = [('a','u',1,.000), ('a','v',2,.090)]
        self.assertEqual(rank_entry_modes(rows, {'u':0., 'v':1.})[0][-1], 1)
        with self.assertRaises(ValueError):
            rank_entry_modes(rows, {'u':float('nan'), 'v':1.})


class OppositeEntryTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(source_origin=1., target_origin=.25,
                         source_sign=-1, target_sign=1, joint_signs=[-1, 1],
                         home=[.15, .1, .2], limits=[[0., .9], [-1., 1.], [-2., 2.]])
        self.q = np.array([[.52, .1, .2], [.35, -.6, -.7], [.2, -.7, -.8]])

    def test_registered_axes(self):
        result = opposite_entry_seed(self.q, **self.args)
        np.testing.assert_allclose(result, [[.15,.1,.2], [.4,.6,-.7], [.55,.7,-.8]])
        self.assertEqual(self.q[1,1], -.6)

    def test_disjoint_travel(self):
        self.args['limits'][0][1] = .5
        self.assertIsNone(opposite_entry_seed(self.q, **self.args))

    def test_requires_explicit_joint_correspondence(self):
        for signs in [[0,1], [-1], [1,1,1]]:
            with self.assertRaises(ValueError):
                opposite_entry_seed(self.q, **dict(self.args, joint_signs=signs))


class DryReturnsTest(unittest.TestCase):
    @staticmethod
    def cycle(branch=1., start=0.):
        return (np.arange(7.) + start,
                np.array([[0.], [branch], [2.], [3.], [2.], [branch], [0.]]),
                [False, False, True, True, False, False, False], 1)

    def test_group_without_changing_the_deposit(self):
        cycles = {'a': self.cycle(), 'b': self.cycle(4.), 'c': self.cycle(1., 9.)}
        ans = merge_dry_returns(cycles)
        self.assertEqual(ans['saved_s'], 2.)
        self.assertTrue(ans['optimal_order'])
        self.assertFalse(ans['joint_verified'])
        last = np.zeros(1)
        for k, i, j in ans['cuts']:
            _, q, on, _ = cycles[k]
            np.testing.assert_array_equal(last, q[i])
            self.assertEqual(sum(on[i:j]), 2)
            last = q[j]
        np.testing.assert_array_equal(last, np.zeros(1))

    def test_near_pose_is_not_a_join(self):
        result = merge_dry_returns({1: self.cycle(), 2: self.cycle(1.00000001)})
        self.assertEqual(result['saved_s'], 0.)
        self.assertEqual(merge_dry_returns({1:self.cycle()})['cuts'], [(1,0,6)])

    def test_invalid_returns(self):
        for what in ('gun', 'pose', 'home', 'time'):
            t, q, on, h = self.cycle()
            if what == 'gun':
                on[1] = True
            elif what == 'pose':
                q[-2] += .2
            elif what == 'home':
                q[[0,-1]] += .2
            else:
                t[5] = t[4]
            with self.assertRaises(ValueError):
                merge_dry_returns({1: self.cycle(), 2: (t, q, on, h)})

    def test_large_group(self):
        ans = merge_dry_returns({k:self.cycle() for k in range(25)})
        self.assertFalse(ans['optimal_order'])
        self.assertEqual(ans['saved_s'], 48.)
        self.assertEqual(len({v[0] for v in ans['cuts']}), 25)
