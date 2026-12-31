"""Check the four collaborative wrappers and the next-item protocol on temporary synthetic data."""
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from make_demo_data import make_demo_data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from utils.configurator import Config
from common.trainer import Trainer
from utils.data_pipeline import make_loaders
from utils.results_store import ckpt_file
from utils.topk_evaluator import ranked_items
from utils.utils import build_model, init_seed
from eval_significance import load_checkpoint_model
from wrappers import get_wrapper
from wrappers.base import loss_to_tensor
from wrappers.companion_filter import excess_action
from wrappers.homology_closure import closure_groups, reduce_boundary
from wrappers.preference_tomography import reconstruct
from wrappers.replicated_scattering import incidence, rewire, scatter


def check_statistics():
    # Missing 012 bounds the three faces meeting at 5; 034 has no filling.
    rows = [(0, 1, 5), (0, 2, 5), (1, 2, 5), (0, 3, 6), (0, 4, 7), (3, 4, 8)]
    redundant, independent = dict(closure_groups(rows, 12))[0]
    assert (1, 2) in redundant and (3, 4) in independent

    # Same item and pair counts, different triple membership.
    from collections import Counter
    from itertools import combinations
    common = ['125', '126', '136']
    catalogs = [['123', '145', '246', '356', *common], ['124', '135', '236', '456', *common]]
    for size in (1, 2):
        counts = [Counter(t for row in rows for t in combinations(row, size)) for rows in catalogs]
        assert counts[0] == counts[1]
    for rows, expected, kills in zip(catalogs, (-0.1, -1.0), (True, False)):
        basis = {}
        for face in rows:
            col = reduce_boundary(face, basis)
            if col:
                basis[max(col)] = col
        assert bool(reduce_boundary('235', basis)) == kills
        # Place item 1 last for the companion calculation in both catalogs.
        pairs = np.array([[1 if j <= '3' else -1 for j in row if j != '1'] for row in rows if '1' in row])
        np.testing.assert_allclose(excess_action(pairs[:, :1], pairs[:, 1:], np.ones(1)), [expected])

    rng = np.random.default_rng(12)
    windows = np.array([rng.choice(10, 3, replace=False) for _ in range(20)])
    r, null = (incidence(w, 11) for w in (windows, rewire(windows, rng)))
    for axis in (0, 1):
        np.testing.assert_array_equal(r.sum(axis), null.sum(axis))
    assert null.max() == 1 and (r != null).nnz
    np.testing.assert_allclose(scatter(r, np.ones((11, 2)), 3), 0, atol=1e-6)
    x = np.array([[1., 0], [2., 0], [-1., 0], [-2., 0], [0., 0], [5., 3]])
    delta = reconstruct(x, [tuple(range(6))], 0.1, 1., 0.1, 16)
    assert delta[5, 0] < 0 and delta[5, 1] == 0 and not delta[:5].any()


def config_at(root, backbone):
    return Config(backbone, 'wrapper_demo', dict(device='cpu', data_path=f'{root}/',
                  embedding_size=16, train_batch_size=16, wrapper_graph_refresh=1,
                  eval_batch_size=16, epochs=2, seed=0, wrapper_pca_dim=7, save_recommended_topk=False,
                  checkpoint_dir=str(root / 'saved')), False)


def check_time_and_candidates(data, valid, test):
    d = data.dataset
    assert len(d.reference_sequences(24)) == 97
    assert d.reference_sequences(24) == test.context.reference_sequences(24)
    for loader, target, expected in [(valid, 5, [0, 4, 0, 7]), (test, 0, [0, 4, 0, 7, 5])]:
        assert loader.get_eval_items()[loader.get_eval_users().numpy() == 96].tolist() == [[target]]
        assert loader.context.history.loc[lambda df: df.userID == 96, 'itemID'].tolist() == expected
    assert 97 not in test.get_eval_users().tolist()  # Do not replace the final cold target with an earlier warm one.
    assert d.graph_signature == valid.context.graph_signature != test.context.graph_signature
    assert 64 not in d.catalog and 0 in d.catalog
    # Even when the test-only item scores highest, it is not a candidate. Repeats are eligible.
    class Probe:
        def full_sort_predict(self, batch):
            score = torch.zeros((len(batch[0]), 65))
            score[:, [0, 64]] = torch.tensor([1., 2.])
            return score

    assert torch.all(ranked_items(Probe(), test, next(iter(test)), 1) == 0)
    for batch in data:
        assert (batch[1] != batch[2]).all() and (batch[2] < 64).all()


def check_wrapper(name, cfg, data, validation):
    init_seed(0)
    batch = next(iter(data))
    users = next(iter(validation))
    bare = build_model(cfg, data).eval()
    raw = bare.modal_features
    native_weights = {key: bare.modal_parameter(key) for key in raw}
    with torch.no_grad():
        baseline = bare.full_sort_predict(users).clone()
    model = get_wrapper(name)(cfg, data, bare).eval()
    params = model.wrapper_params()
    assert all(bare.modal_parameter(key) is weight for key, weight in native_weights.items())
    initial = [p.detach().clone() for p in params]
    with torch.no_grad():
        for key, table in model().items():
            assert torch.equal(table, raw[key]), name
        torch.testing.assert_close(model.full_sort_predict(users), baseline)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(3):
        model.train()
        model.pre_epoch_processing()
        opt.zero_grad()
        loss = loss_to_tensor(model.calculate_loss(batch))
        assert torch.isfinite(loss), name
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params), name
        opt.step()
    assert any(not torch.equal(p, old) for p, old in zip(params, initial)), name
    model.eval()
    with torch.no_grad():
        assert any(not torch.equal(x, raw[k]) for k, x in model().items()), name
        saved = deepcopy(model.state_dict())
        expected = model.full_sort_predict(users).clone()
        assert torch.isfinite(expected).all(), name
        params[0].add_(1)
        model.clear_eval_embedding()
        model.backbone.clear_eval_embedding()
        model.full_sort_predict(users)
        model.load_state_dict(saved)
        torch.testing.assert_close(model.full_sort_predict(users), expected)
    print(cfg['model'], name, 'passed')


def check_trainer(cfg, data, valid, test):
    class CountTest(Trainer):
        calls = 0

        def evaluate(self, eval_data, is_test=False, idx=0):
            if eval_data is test:
                assert is_test and self.calls == 0
                assert self.model._graph_signature == test.context.graph_signature
                self.calls += 1
            return super().evaluate(eval_data, is_test, idx)

    init_seed(0)
    model = build_model(cfg, data)
    trainer = CountTest(cfg, model)
    _, _, result = trainer.fit(data, valid, test)
    assert trainer.calls == 1
    path = ckpt_file(cfg['checkpoint_dir'], cfg['model'], 'wrapper_demo', 'raw')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    assert checkpoint['best_test_upon_valid'] == result
    assert checkpoint['config']['next_item_signature'] == cfg['next_item_signature']
    restored = load_checkpoint_model(cfg['model'], 'wrapper_demo', 'raw', cfg['checkpoint_dir'], 'cpu',
                                     data_dir=cfg['data_path'])
    assert restored.model._graph_signature == test.context.graph_signature
    assert trainer.evaluate(restored.test_data) == result
    print('Leave-one-out, ranking and validation-selected test passed')


if __name__ == '__main__':
    check_statistics()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_demo_data(root)
        cfg = config_at(root, 'VBPR')
        data, valid, test = make_loaders(cfg)
        check_time_and_candidates(data, valid, test)
        for wrapper in ('homology_closure', 'companion_filter', 'replicated_scattering', 'preference_tomography'):
            check_wrapper(wrapper, cfg, data, valid)
        for name in ('ItemKNNCBF', 'FREEDOM'):
            cfg = config_at(root, name)
            data, valid, test = make_loaders(cfg)
            check_wrapper('companion_filter', cfg, data, valid)
        check_trainer(cfg, data, valid, test)
