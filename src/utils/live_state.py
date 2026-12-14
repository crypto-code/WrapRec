# coding: utf-8
"""Live run state for the web dashboard (scripts/dashboard.py).

The training process (one ``main.py`` per cell under run_*.sh) writes ``<live_dir>/state.json`` atomically after
every epoch and about once a second inside an epoch; the dashboard server is a separate process that only reads
it, so it keeps working across cells. Sessions are tied together by the ``CRAFT_SESSION`` / ``CRAFT_QUEUE``
environment variables that ``run_*.sh --dashboard`` exports (a bare ``main.py --live`` starts a new session).

Also builds the model diagram: a generic description of the wrapper stack and backbone read from the live module
tree (``describe_model``), so a new wrapper shows up without extra code.
"""
import json
import os
import time

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'reports')
DEFAULT_DIR = os.path.join(REPORTS_DIR, 'live')
GRAPHS_FILE = os.path.join(REPORTS_DIR, 'model_graphs.json')  # kept (unlike reports/live): diagrams of cells already run


def live_dir():
    return os.environ.get('CRAFT_LIVE_DIR') or DEFAULT_DIR


def curves_dir(directory):
    """Per-epoch curves of finished cells. Shared by every run (run_*.sh gives each run its own state dir but one
    curves dir via CRAFT_CURVES_DIR) and kept between launches."""
    return os.environ.get('CRAFT_CURVES_DIR') or os.path.join(directory, 'curves')


def _count(params):
    seen, n = set(), 0
    for p in params:
        if id(p) not in seen:
            seen.add(id(p))
            n += p.numel()
    return n


def describe_model(model):
    """Nodes/edges of the wrapper stack around a backbone: ``{'levels': [...], 'backbone': {...}}``.

    Each level is one wrapper (outermost first) with its registered name, the side it acts on ('input' features,
    'output' scores, 'both', 'none'), its own parameter count and the names of its own sub-modules."""
    levels, cur = [], model
    while hasattr(cur, 'backbone') and hasattr(cur, 'wrapper_params'):
        own = [p for p in cur.wrapper_params()]
        # parameters owned by this level only (the stack's wrapper_params() also includes the inner wrappers')
        inner = cur.backbone
        inner_own = {id(p) for p in inner.wrapper_params()} if hasattr(inner, 'wrapper_params') else set()
        mine = [p for p in own if id(p) not in inner_own]
        levels.append({
            'name': getattr(cur, 'name', None) or type(cur).__name__,
            'cls': type(cur).__name__,
            'side': getattr(cur, 'side', 'output'),
            'params': _count(mine),
            'modules': [n for n, m in cur.named_children() if n != 'backbone'],
            'doc': (type(cur).__doc__ or '').strip().split('\n')[0][:140],
        })
        cur = cur.backbone
    feats = {}
    try:
        feats = {k: (None if v is None else list(v.shape)) for k, v in cur.modal_features.items()}
    except Exception:
        pass
    return {
        'levels': levels,
        'backbone': {'name': type(cur).__name__, 'params': _count(cur.parameters()),
                     'features': {k: v for k, v in feats.items() if v is not None}},
        'total_params': _count(model.parameters()),
    }


def remember_graph(dataset, model, tag, graph, path=GRAPHS_FILE):
    """Persist one cell's model diagram under ``"<dataset>/<model>|<tag>"`` so the dashboard can show it later, when
    the cell is skipped because its result is already stored. Best effort: never fails training."""
    try:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                store = json.load(f)
        except (OSError, ValueError):
            store = {}
        store[f'{dataset}/{model}|{tag}'] = graph
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(store, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        pass


class LiveState:
    def __init__(self, wrapper, queue, device_name='', directory=None):
        self.dir = directory or live_dir()
        self.curves = curves_dir(self.dir)
        os.makedirs(self.curves, exist_ok=True)
        self.path = os.path.join(self.dir, 'state.json')
        session = os.environ.get('CRAFT_SESSION') or time.strftime('%Y%m%d-%H%M%S')
        env_queue = [c for c in os.environ.get('CRAFT_QUEUE', '').split(',') if '/' in c]
        queue = [f'{d}/{m}' for d, m in queue]
        old = {}
        try:
            with open(self.path, 'r', encoding='utf-8') as f:
                old = json.load(f)
        except Exception:
            pass
        if old.get('session') == session:
            self.s = old
        else:
            self.s = {'session': session, 'started': time.time(), 'cells': {}}
        self.s.update(wrapper=wrapper or 'raw', device=device_name, finished=False,
                      pid=int(os.environ.get('CRAFT_RUN_PID') or os.getpid()))  # the run script when there is one
        cells = env_queue or queue
        # keep finished cells of this session, add the (rest of the) queue as pending
        self.s['queue'] = [{'key': k, 'dataset': k.split('/')[0], 'model': k.split('/')[1],
                            'status': self.s['cells'].get(k, {}).get('status_kind', 'pending')} for k in cells]
        self.s['current'] = None
        self._last_write = 0.0
        self.write(force=True)

    # ------------------------------------------------------------------ io
    def write(self, force=False):
        now = time.time()
        if not force and now - self._last_write < 0.8:
            return
        self._last_write = now
        self.s['updated'] = now
        tmp = self.path + '.tmp'
        try:
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(self.s, f)
            os.replace(tmp, self.path)
        except OSError:  # the live folder is scratch and may be gone (dashboard closed): training must go on
            pass

    def _set_queue_status(self, key, kind):
        for q in self.s['queue']:
            if q['key'] == key:
                q['status'] = kind
                return
        self.s['queue'].append({'key': key, 'dataset': key.split('/')[0], 'model': key.split('/')[1], 'status': kind})

    # ------------------------------------------------------------------ events
    def start_job(self, dataset, model, total_epochs):
        key = f'{dataset}/{model}'
        self.s['current'] = {'key': key, 'dataset': dataset, 'model': model, 'total_epochs': total_epochs,
                             'epoch': 0, 'batch': 0, 'total_batches': 0, 'phase': 'train', 'loss': None,
                             'started': time.time(), 'curve': [], 'graph': None, 'best_valid': None,
                             'best_test': None, 'epoch_sec': None}
        self._set_queue_status(key, 'running')
        self.write(force=True)

    def set_model(self, model):
        if self.s.get('current') is None:
            return
        c = self.s['current']
        try:
            c['graph'] = describe_model(model)
            remember_graph(c['dataset'], c['model'], self.s.get('wrapper') or 'raw', c['graph'])
        except Exception as e:  # the diagram must never break training
            c['graph'] = {'error': f'{type(e).__name__}: {e}'}
        self.write(force=True)

    def set_terms(self, names):
        """Names of the loss terms in the order the trainer sums them (wrappers expose ``term_names``)."""
        c = self.s.get('current')
        if c is not None and names:
            c['terms'] = [str(n) for n in names]

    def batch(self, epoch, batch_idx, total_batches, loss):
        c = self.s.get('current')
        if c is None:
            return
        c.update(epoch=epoch, batch=batch_idx, total_batches=total_batches, phase='train', loss=float(loss))
        self.write()

    def evaluating(self):
        c = self.s.get('current')
        if c is not None:
            c['phase'] = 'eval'
            self.write(force=True)

    def epoch(self, epoch, train_loss, valid_score, test_result, is_best, epoch_sec):
        c = self.s.get('current')
        if c is None:
            return
        parts = train_loss if isinstance(train_loss, (list, tuple)) else [train_loss]
        nb = max(1, int(c.get('total_batches') or 1))
        parts = [float(x) / nb for x in parts]                          # per-batch mean (the trainer sums over batches)
        t20 = (test_result or {}).get('recall@20') if isinstance(test_result, dict) else None
        n20 = (test_result or {}).get('ndcg@20') if isinstance(test_result, dict) else None
        c['curve'].append({'epoch': epoch, 'valid': float(valid_score), 'test_r20': t20, 'test_n20': n20,
                           'loss': [float(x) for x in parts], 'best': bool(is_best), 'sec': round(epoch_sec, 2)})
        c.update(epoch=epoch, phase='train', epoch_sec=round(epoch_sec, 2))
        if is_best:
            c['best_valid'] = float(valid_score)
            c['best_test'] = test_result if isinstance(test_result, dict) else None
        self.write(force=True)

    def finish_job(self, record):
        c = self.s.get('current') or {}
        key = f"{record['dataset']}/{record['model']}"
        kind = 'failed' if str(record.get('status', '')).startswith('FAILED') else \
            'skipped' if str(record.get('status', '')).startswith('SKIPPED') else 'done'
        self.s['cells'][key] = {'record': record, 'status_kind': kind, 'finished': time.time()}
        self._set_queue_status(key, kind)
        if kind == 'done' and c.get('curve'):
            tag = (self.s.get('wrapper') or 'raw')
            path = os.path.join(self.curves, f"{record['model']}-{record['dataset']}-{tag}.json")
            try:
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump({'curve': c['curve'], 'graph': c.get('graph'), 'terms': c.get('terms')}, f)
            except Exception:
                pass
        self.s['current'] = None
        self.s['finished'] = all(q['status'] in ('done', 'failed', 'skipped') for q in self.s['queue'])
        self.write(force=True)

    def cached(self, record):
        """A cell skipped because its result is already stored."""
        key = f"{record['dataset']}/{record['model']}"
        self.s['cells'][key] = {'record': record, 'status_kind': 'done', 'finished': time.time(), 'cached': True}
        self._set_queue_status(key, 'done')
        self.s['finished'] = all(q['status'] in ('done', 'failed', 'skipped') for q in self.s['queue'])
        self.write(force=True)
