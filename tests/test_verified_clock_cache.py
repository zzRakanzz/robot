"""Verified history lookup keeps bounded resident clocks when batches accumulate."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import glueplan

B = Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    import current_verified_playback as playback


class ClockCacheTests(unittest.TestCase):
    def test_browse_reopen_and_change(self):
        with TemporaryDirectory() as d,patch.object(playback,'task_references',return_value={}):
            station=SimpleNamespace(scenario=SimpleNamespace(profile=SimpleNamespace(profile_id='x',robot_ids=['arm'])),
                                    results_dir=Path(d),paper_physical_components={'plate':'v1'},original_source={})
            with patch.object(playback,'input_backend',return_value=Path(d)):
                store=playback.CurrentVerifiedPlayback(station)
            def make(i,version='v1'):
                path=Path(d)/'paper_closed_loop'/str(i)/'publication.json'
                path.parent.mkdir(parents=True,exist_ok=True)
                row=dict(profile_id='x',batch_id=str(i),accepted=True,joint_verified=True,
                         scene_binding=dict(physical_components={'plate':version},source_task_references={}),
                         clock=dict(robot_ids=['arm'],rows=[dict(robots={'arm':{}})]))
                path.write_text(json.dumps(row),encoding='utf8')
                return path
            for i in range(6):
                make(i)
            with patch.object(store,'summary',side_effect=lambda data:data['batch_id']):
                self.assertEqual(set(store.catalog()),set('012345'))
            self.assertEqual(len(station.verified_clock_cache),1)
            self.assertEqual(len(station.verified_clock_paths),6)
            with patch.object(store,'publication_paths',side_effect=AssertionError('index should hit')):
                record=store.load('5')
                self.assertEqual(record['batch_id'],'5')
                self.assertIs(record,store.load('5'))
            self.assertEqual(len(station.verified_clock_cache),1)
            self.assertIsNotNone(store.load('2'))
            make(5,'changed')
            self.assertIsNone(store.load('5'))
            self.assertIsNone(store.load('absent'))
            self.assertLessEqual(len(station.verified_clock_cache),1)


if __name__=='__main__':
    unittest.main()

