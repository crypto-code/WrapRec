from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import eval_significance
from scripts.make_demo_data import DATASET, USERS, make_demo_data
from utils.configurator import Config
from utils.dataloader import TrainDataLoader
from utils.dataset import RecDataset
from utils.results_store import ckpt_file
from utils.utils import build_model, init_seed


class SignificanceDataDirectoryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.saved = self.root / 'saved'
        self.cache = self.saved / 'per_user'
        self.data = self.root / 'data'
        original_data = self.root / 'original-data'
        make_demo_data(original_data)

        self.checkpoints = []
        for tag in ('raw', 'muse'):
            config = Config('BPR', DATASET, dict(
                device='cpu', data_path=str(original_data) + os.sep, seed=999,
                wrapper=None if tag == 'raw' else tag, eval_batch_size=8,
                wrapper_dim=8, wrapper_shared_dim=8, wrapper_hist_len=4,
                wrapper_encoder='mean', wrapper_c=0.5,
            ))
            train, _, _ = RecDataset(config).split()
            init_seed(config['seed'])
            model = build_model(config, TrainDataLoader(config, train))
            checkpoint = Path(ckpt_file(self.saved, 'BPR', DATASET, tag))
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state_dict=model.state_dict(), config=config.final_config_dict), checkpoint)
            self.checkpoints.append(checkpoint)
        original_data.rename(self.data)

    def score(self, *options):
        output = StringIO()
        with patch.multiple(eval_significance, CUR_DIR=str(self.root), PER_USER_DIR=str(self.cache)), \
                redirect_stdout(output), redirect_stderr(output):
            code = eval_significance.main(['--wrapper', 'muse', '-m', 'BPR', '-d', DATASET, '--device', 'cpu', *options])
        return code, output.getvalue()

    def report_row(self):
        report = self.root / 'reports' / 'muse_significance.json'
        return json.loads(report.read_text())[f'BPR/{DATASET}']

    def test_scores_relocated_data_and_refreshes_cache_for_an_override(self):
        checkpoint_stamps = [path.stat().st_mtime_ns for path in self.checkpoints]
        code, output = self.score()
        self.assertEqual(code, 0, output)
        self.assertEqual(self.report_row()['recall@20']['n'], USERS)
        self.assertEqual(self.report_row()['data_dir'], str(self.data))

        custom_data = self.root / 'relocated datasets'
        self.data.rename(custom_data)
        code, output = self.score('--data-dir', str(custom_data))
        self.assertEqual(code, 0, output)
        self.assertEqual(self.report_row()['data_dir'], str(custom_data))
        for tag in ('raw', 'muse'):
            with np.load(self.cache / f'BPR-{DATASET}-{tag}.npz', allow_pickle=False) as scores:
                self.assertEqual(json.loads(scores['meta'].item())['data_dir'], str(custom_data))
        self.assertEqual([path.stat().st_mtime_ns for path in self.checkpoints], checkpoint_stamps)

    def test_missing_data_is_a_scoring_failure_even_with_old_results(self):
        code, output = self.score()
        self.assertEqual(code, 0, output)
        missing_data = self.root / 'missing-data'
        code, output = self.score('--data-dir', str(missing_data))
        self.assertEqual(code, 1, output)
        self.assertIn(f'{missing_data / DATASET / (DATASET + ".inter")}', output)
        self.assertIn(f'[significance] BPR/{DATASET} failed:', output)
        self.assertNotIn('missing checkpoint', output)
