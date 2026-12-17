import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from glueplan.station_fleet import _save_recovery, _resume_recovery


class RecoveryCheckpoint(unittest.TestCase):
    def setUp(self):
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path=Path(directory.name)/'checkpoint.json'
        def route(task):
            event=dict(phase='glue' if task else 'hold',task=task,start=0,end=.1)
            return dict(time_s=[0,.1],q7=[[0.]*7,[0.]*7],events=[event])
        self.launch=dict(paths=dict(a=route('first'),b=route(None)))
        self.state=dict(paths=dict(a=route('first'),b=route('second')),pending=['third'])
        _save_recovery(self.path,'original',self.state)

    def restore(self,key='original',gap=.02):
        return _resume_recovery(self.path,key,self.launch,['first','second','third'],
                                lambda robot,q:q,lambda a,b:gap)

    def test_restores_accepted_and_rechecks_peers(self):
        self.state['attempts']=[dict(task='second',stage='follow'),dict(task='second',stage='accepted')]
        _save_recovery(self.path,'original',self.state)
        out=self.restore()
        self.assertEqual(out['attempts'],self.state['attempts'])
        self.assertEqual(out['paths'],self.state['paths'])
        self.assertEqual(out['pending'],['third'])
        self.assertEqual(out['report']['checks'][0]['count'],3)
        with self.assertRaisesRegex(ValueError,'peer conflict'):
            self.restore(gap=.006)

    def test_changed_launch_ignored_and_damage_rejected(self):
        self.assertIs(self.restore(key='changed'),self.launch)
        self.path.write_bytes(self.path.read_bytes().replace(b'third',b'fourth'))
        with self.assertRaisesRegex(ValueError,'Damaged'):
            self.restore()

    def test_duplicate_recovered_task_rejected(self):
        self.state['paths']['b']=self.state['paths']['a']
        _save_recovery(self.path,'original',self.state)
        with self.assertRaisesRegex(ValueError,'Mismatched'):
            self.restore()
