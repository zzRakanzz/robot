import json
from pathlib import Path
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch

from training_api import train_station


class TestPublicTraining(TestCase):
    def test_reject_mixed_initialization(self):
        with self.assertRaises(ValueError):
            train_station('station.zip', 'out', cold=True, model_dir='weights')

    def test_isolated_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            data = {'scheduled': 2, 'active': 3, 'joint_verified': True}
            (p/'summary.json').write_text(json.dumps(data))
            with patch('training_api.subprocess.run') as call:
                for flags, expected in [({}, []), ({'cold':True}, ['--cold']),
                                        ({'prior':p/'w'}, ['--learn-from', str(p/'w')]),
                                        ({'model_dir':p/'m'}, ['--model-dir', str(p/'m')])]:
                    self.assertEqual(train_station(p/'工站.zip', p, **flags), data)
                    args = call.call_args.args[0]
                    self.assertEqual(args[0], sys.executable)
                    self.assertEqual(args[args.index('--passes')+1:], ['2'] + expected)
                    self.assertIn(str(p/'工站.zip'), args)
                    self.assertTrue(call.call_args.kwargs['check'])
