import unittest
from glueplan.window_schedule import reserve_window,find_hold,hold_at_node


def motion(r, t):
    return dict(time_s=[0.,1.,t,t+1],q7=[[r],[r+1],[r+2],[r]],events=[
        dict(start=0.,end=1.,phase='air',task=r,tool='t'),
        dict(start=1.,end=t,phase='glue',task=r,tool='t'),
        dict(start=t,end=t+1,phase='exit',task=r,tool='t')])


class WindowSchedule(unittest.TestCase):
    def setUp(self):
        self.paths={x:motion(x,2+x/10) for x in (0,10,20,30)}
        self.tasks={x:x for x in self.paths}

    def run_case(self):
        return reserve_window(self.paths,self.tasks,lambda r,q:q[0],lambda a,b:abs(a-b))

    def test_elapsed_entry_reduces_exit_budget(self):
        from unittest.mock import patch
        from glueplan.fleet_launch import reserve_chains
        def gap(a,b):
            # Entry collides only when the two approach segments coincide.
            x,y=sorted((a,b))
            return 0. if .4<x<.6 and 10.4<y<10.6 else 1.
        paths={r:self.paths[r] for r in (0,10)}
        for r,p in paths.items():
            p['q7'][-1]=[r+3.]
        tasks={r:r for r in paths}
        def solve(end):
            return reserve_window(paths,tasks,lambda r,q:q[0],gap,
                                  step_s=.5,finish_limit_s=end)
        short=solve(4.)
        self.assertFalse(short['passed'])
        self.assertEqual(short['stage'],'entry')
        with patch('glueplan.window_schedule.reserve_chains',wraps=reserve_chains) as search:
            fit=solve(4.5)
        self.assertTrue(fit['passed'])
        self.assertAlmostEqual(fit['report']['makespan_s'],4.5)
        self.assertAlmostEqual(search.call_args_list[0].kwargs['finish_limit_s'],1.5)
        self.assertAlmostEqual(search.call_args_list[1].kwargs['finish_limit_s'],1.)

    def test_preserve(self):
        out=self.run_case()
        self.assertTrue(out['passed'])
        self.assertEqual(out['overlap_s'],1.)
        self.assertEqual(out['report']['makespan_s'],6.)
        for r,p in out['paths'].items():
            g=[e for e in p['events'] if e['phase']=='glue']
            self.assertEqual(len(g),1)
            self.assertEqual(g[0]['start']+g[0]['end'],6.)
            self.assertEqual(p['q7'][0],p['q7'][-1])
            self.assertEqual(g[0]['task'],r)

    def test_window_replaces_sequential_launch_only_after_full_review(self):
        from glueplan.window_schedule import schedule_windows
        from glueplan.fleet_launch import delayed
        from glueplan.fleet_repair import check_peers
        paths={r:delayed(p,float(r))for r,p in self.paths.items()}
        pose=lambda r,q:q[0]
        gap=lambda a,b:abs(a-b)
        fleet=dict(paths=paths,report=check_peers(paths,pose,gap))
        windows=dict(accepted=[dict(tasks=self.tasks)])
        out=schedule_windows(fleet,windows,pose,gap)
        self.assertEqual(out['window_schedule']['full_overlap_s'],1.)
        self.assertEqual(out['report']['makespan_s'],6.)
        self.assertEqual(len(out['report']['checks']),6)
        self.assertEqual(paths[30]['time_s'][-1],36.)

    def test_pair_blocked_in_both_directions_is_shared_only_within_clock(self):
        from glueplan.window_schedule import schedule_windows
        from glueplan.fleet_launch import delayed
        from glueplan.fleet_repair import check_peers
        paths={r:delayed(p,float(r))for r,p in self.paths.items()}
        pose=lambda r,q:q[0]
        def gap(a,b):
            a,b=sorted((a,b))
            return 0. if (a in (.5,1.) and b in (10.5,11.) and (a==.5 or b==10.5)) else .05
        for r in (0,10):
            p=paths[r]
            j=p['time_s'].index(float(r)+1.)
            p['time_s'].insert(j,float(r)+.5)
            p['q7'].insert(j,[float(r)+.5])
        fleet=dict(paths=paths,report=check_peers(paths,pose,gap))
        windows=dict(accepted=[dict(tasks=self.tasks)]*2)
        self.assertIs(schedule_windows(fleet,windows,pose,gap,step_s=1.),fleet)
        self.assertEqual([x['reused']for x in windows['schedule_trials']],[False,True])
        self.assertEqual(windows['schedule_trials'][0]['stage'],'entry')

    def test_window_blocked(self):
        self.paths[10]['q7'][1:3]=[[1],[2]]
        self.assertEqual(self.run_case()['stage'],'window')

    def test_unknown(self):
        self.tasks[0]=-1
        with self.assertRaises(ValueError):
            self.run_case()

    def test_window_predictor_cannot_override_geometry(self):
        from glueplan.window_schedule import select_windows
        def run():
            return select_windows(self.paths,lambda r,q:q[0],lambda a,b:abs(a-b),
                                  predict=lambda *args:self.fail('no ranking choice'))
        result=run()
        self.assertEqual(result['accepted'][0]['predicted_pairs'],0)
        self.paths[10]['q7'][1]=[1.]
        self.assertEqual(len(run()['rejected']),1)

    def test_rank_only_tied_feasible_windows(self):
        from glueplan.window_schedule import select_windows
        p=self.paths[0]
        p['events'][-1]['phase']='air'
        p['events'].extend([dict(phase='glue',start=3.,end=4.,task='second',tool='t'),
                            dict(phase='exit',start=4.,end=5.,task=None,tool='t')])
        p['time_s'].extend([4.,5.])
        p['q7'].extend([[2],[0]])
        def predict(block,pair):
            e=next(e for e in block[0]['events'] if e['phase']=='glue')
            return .1 if e['task']=='second' else .9
        graph=select_windows(self.paths,lambda r,q:q[0],lambda a,b:abs(a-b),predict=predict)
        self.assertEqual([x['tasks'][0] for x in graph['accepted']],['second',0])
        self.assertEqual([x['predicted_pairs'] for x in graph['accepted']],[6,6])

    def test_append_at_shared_boundary(self):
        from glueplan.chain_extension import extend_tail
        p=motion(0,2.)
        v=motion(0,2.)
        v['q7'][-1:]=[[4],[5],[0]]
        v['time_s'].extend([4.,5.])
        v['events'][-1]['phase']='air'
        v['events']+=[dict(start=3.,end=4.,phase='glue',task=1,tool='t'),
                      dict(start=4.,end=5.,phase='exit',task=1,tool='t')]
        result=extend_tail({'r':p},{'r':v})
        self.assertEqual(result['changes'][0]['added'],[1])
        self.assertFalse(result['joint_verified'])
        v['q7'][2]=[2.1]
        self.assertFalse(extend_tail({'r':p},{'r':v})['changes'])

    def test_choose_pause_using_interpolated_distance(self):
        a=motion(0,2.)
        b=motion(10,2.)
        b['q7']=[[0.],[2.],[3.],[4.]]
        gap=lambda a,b:abs(a-b)
        pose=lambda r,q:q[0]
        self.assertIsNone(find_hold(a,0,b,1,pose,gap,before_s=3.))
        a['q7'][2]=[-1.]
        best=find_hold(a,0,b,1,pose,gap,before_s=3.)
        self.assertEqual(best['index'],2)
        p=hold_at_node(a,best['index'],.25)
        self.assertEqual(p['time_s'],[0.,1.,2.,2.25,3.25])
        self.assertEqual(p['q7'][2],p['q7'][3])

    def test_hold_does_not_split_glue(self):
        a=motion(0,2.)
        a['time_s'].insert(2,1.5)
        a['q7'].insert(2,[1.5])
        with self.assertRaises(ValueError):
            hold_at_node(a,2,.2)

    def test_parked_pair(self):
        self.paths[10]['q7'][0]=[0]
        res=self.run_case()
        self.assertFalse(res['passed'])
        self.assertEqual(res['stage'],'entry')
        self.assertLess(res['report']['trials'],10)
