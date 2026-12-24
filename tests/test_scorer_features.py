import os
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.make_demo_data import DATASET, ITEMS, make_demo_data
from utils.configurator import Config
from utils.dataloader import EvalDataLoader, TrainDataLoader
from utils.dataset import RecDataset
from utils.utils import build_model, init_seed
from wrappers import WrapperNotSupported


class ScorerFeaturesTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data_path = temp.name + os.sep
        self.dataset_path = make_demo_data(temp.name)

    def build(self, wrapper, **options):
        settings = dict(data_path=self.data_path, device='cpu', wrapper=wrapper, seed=999,
                        train_batch_size=4, wrapper_shared_dim=8, wrapper_dim=8,
                        wrapper_encoder='mean', wrapper_hist_drop=0.0, wrapper_c=0.5)
        config = Config('BPR', DATASET, {**settings, **options})
        train, valid, _ = RecDataset(config).split()
        init_seed(config['seed'])
        train_loader = TrainDataLoader(config, train, batch_size=4)
        valid_loader = EvalDataLoader(config, valid, additional_dataset=train, batch_size=4)
        return build_model(config, train_loader), train_loader, valid_loader

    def test_muse_distills_into_bpr_with_only_a_custom_text_file(self):
        self.dataset_path.joinpath('text_feat.npy').rename(self.dataset_path / 'custom_text.npy')
        model, train, valid = self.build('muse', text_feature_file='custom_text.npy',
                                         vision_feature_file='missing.npy')
        self.assertEqual(model.content.keys, ['t'])
        self.assertEqual(model.backbone.modal_features, {'v': None, 't': None})
        losses = model.calculate_loss(next(iter(train)))
        self.assertEqual(model.term_names[-1], 'score KD')
        gradient, = torch.autograd.grad(losses[-1], model.backbone.item_embedding.weight)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.norm().item(), 0)

        model.eval()
        scores = model.full_sort_predict(next(iter(valid)))
        self.assertEqual(scores.shape, (4, ITEMS))
        self.assertTrue(torch.isfinite(scores).all())

    def test_missing_content_skips_muse_but_not_bpr_or_trivial(self):
        missing = dict(vision_feature_file='missing_image.npy', text_feature_file='missing_text.npy')
        with self.assertRaisesRegex(WrapperNotSupported, r'muse:.*vision_feature_file.*text_feature_file'):
            self.build('muse', **missing)
        raw, _, valid = self.build(None, **missing)
        trivial, _, _ = self.build('trivial', **missing)
        batch = next(iter(valid))
        self.assertEqual(raw.modal_features, {'v': None, 't': None})
        torch.testing.assert_close(raw.full_sort_predict(batch), trivial.full_sort_predict(batch))
