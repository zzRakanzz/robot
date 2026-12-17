from unittest import TestCase
from unittest.mock import patch
from study_connection_rank import replay, auc, pair_counts, geometry_blend


class ReplayTest(TestCase):
    def test_fusion_uses_training_prefix_only(self):
        trials = [dict(fit_size=40,score=.5,nearest=0.,farthest=2.)]
        history = [[1.,0.,1.,i%2] for i in range(40)]
        with patch('study_connection_rank.rank', return_value=dict.fromkeys(range(40),.5)) as fit:
            a = list(geometry_blend(history+[[1.,0.,0.,1]],trials))
            b = list(geometry_blend(history+[[9.,9.,9.,0]],trials))
        self.assertEqual(a,b)
        self.assertEqual(fit.call_args.args[0],history)
        self.assertEqual(a[0]['geometry'],.25)
        self.assertEqual(a[0]['blend'],.375)
        with self.assertRaises(ValueError):
            list(geometry_blend(history,trials))

    def test_old_coverage_and_no_repeat_label(self):
        points = {'a': [[0,0,0],[1,0,0]], 'b': [[1,0,0],[2,0,0]]}
        calls = [dict(call=i,selected_task=t,layer='along',covered_task_ids=list(c),covered=len(c))
                 for i,(t,c) in enumerate([('a',''),('a','a'),('b','ab')],1)]
        with patch('study_connection_rank.rank',side_effect=lambda h,x: {next(iter(x)):len(h)}) as fn:
            history, trials = replay(points,calls)
        self.assertEqual(fn.call_count,2)
        self.assertEqual([x[-1] for x in history],[0,1])
        self.assertEqual([t['score'] for t in trials],[0,1])
        self.assertEqual(trials[1]['nearest'],0)
        self.assertGreater(trials[1]['farthest'],0)
        with self.assertRaises(ValueError):
            replay(points,calls[1:])

    def test_tied_and_single_class(self):
        trials = [dict(label=1,score=.7),dict(label=0,score=.7),dict(label=0,score=.2)]
        self.assertEqual(auc(trials,lambda r:r['score']),.75)
        self.assertIsNone(auc(trials[1:],lambda r:r['score']))

    def test_pair_split_conserves_ties(self):
        rows = [dict(label=y,score=p,fit_size=size) for y,p,size in
                [(1,.6,40),(0,.6,40),(1,.4,71),(0,.3,71)]]
        score = lambda r:r['score']
        self.assertEqual(pair_counts(rows,score,same_fit=True),(1.5,2))
        self.assertEqual(pair_counts(rows,score,same_fit=False),(1.,2))
        self.assertEqual(pair_counts(rows,score),(2.5,4))
