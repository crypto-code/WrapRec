# coding: utf-8
"""Where finished results live, and how to get them back (python standard library only).

A cell (dataset, model, mode) is "done" when a stored result exists, so nothing has to be retrained. Every mode has
its own results file next to its report: ``reports/baseline_results.json`` (+ ``baseline.md``) for the raw backbones and
``reports/<wrapper>_results.json`` (+ ``<wrapper>_results.md``) for a wrapper (``+`` -> ``_``). Sources, first hit wins
per (dataset, model):

  1. ``reports/<name>_results.json``      the mode's own results file (``baseline_results.json`` for raw)
  2. ``reports/benchmark_history.json``   legacy single file holding every mode; still read so old runs are not lost,
                                          never written any more
  3. ``reports/<report>.md``              the HTML table itself (a copy of a report is enough to restore its results)

If ``reports/`` is lost or cleaned, a finished cell is still recognised from the checkpoint folder (``recover_record``):
  4. ``<ckpt>/<mode>/<M>-<ds>-<mode>-result.json``  the record written next to the checkpoint when the cell finished
  5. the ``-best.pth`` itself, when no ``-latest.pth`` resume file exists (the trainer removes it on completion): the
     best validation/test metrics are read from the checkpoint (epochs and run time are not stored there: "n/a").

Checkpoints are kept per mode: ``saved/baseline/`` for the raw backbones, ``saved/<wrapper>/`` for a wrapper
(``+`` -> ``_``); see ``ckpt_file`` / ``find_ckpt``.
"""
import json
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from math import isfinite
import os
import re

from utils.file_io import atomic_open, file_lock

OK_STATUS = ('✓ CONVERGED', '✓ COMPLETED')
_CELL = re.compile(r'<td[^>]*>(.*?)</td>', re.S)
_ROW = re.compile(r'<tr[^>]*>(.*?)</tr>', re.S)
_TAG = re.compile(r'<[^>]+>')


def mode_of(wrapper):
    return (wrapper or 'raw').lower()


def artifact_scope(protocol='sequential', group='default'):
    """Subdirectory shared by reports, checkpoints, dashboard and paired scoring."""
    if protocol == 'static' and group == 'default':
        return ''
    if protocol != 'sequential' or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', group):
        raise ValueError('--run-group is for --protocol sequential; use only letters, digits, _ and -')
    return os.path.join('sequential', group)


def stem(mode):
    """File stem of a mode's report: ``baseline`` for the raw backbones, ``<wrapper>_results`` otherwise."""
    mode = mode_of(mode)
    return 'baseline' if mode == 'raw' else f"{mode.replace('+', '_')}_results"


def json_stem(mode):
    """File stem of a mode's results file: ``baseline_results`` for the raw backbones, ``<wrapper>_results``."""
    mode = mode_of(mode)
    return 'baseline_results' if mode == 'raw' else stem(mode)


def ckpt_subdir(mode):
    """Folder under the checkpoint root: ``baseline`` for the raw backbones, ``<wrapper>`` otherwise (``+`` -> ``_``,
    like the report names, so ``adapter+distill`` lives in ``adapter_distill``)."""
    mode = mode_of(mode)
    return 'baseline' if mode == 'raw' else mode.replace('+', '_')


def ckpt_file(root, model, dataset, mode, kind='best'):
    """Where a cell's checkpoint is written: ``<root>/<baseline|wrapper>/<Model>-<dataset>-<mode>-<kind>.pth``
    (``kind`` = ``best`` or the mid-run ``latest``). The mode stays in the file name so a file moved elsewhere is
    still self-describing."""
    return os.path.join(root, ckpt_subdir(mode), f"{model}-{dataset}-{mode_of(mode)}-{kind}.pth")


def _cell_lock_path(root, artifact, model, dataset):
    key = json.dumps([artifact.lower(), model.lower(), dataset.lower()]).encode()
    return os.path.join(root, '.locks', sha256(key).hexdigest() + '.lock')


def report_cell_lock(root, model, dataset, mode):
    """Protect one report cell even when workers use different checkpoint roots."""
    return file_lock(_cell_lock_path(root, 'report:' + json_stem(mode), model, dataset))


@contextmanager
def checkpoint_locks(root, model, dataset, modes):
    """Keep checkpoint writes and paired readers from overlapping for these arms."""
    paths = {_cell_lock_path(root, 'checkpoint:' + mode_of(mode), model, dataset) for mode in modes}
    with ExitStack() as stack:
        for path in sorted(paths):
            stack.enter_context(file_lock(path))
        yield


def find_ckpt(root, model, dataset, mode, kind='best'):
    """Existing checkpoint of a cell: the subfolder layout first, then the old flat ``<root>/<name>.pth`` (so
    checkpoints written before the subfolders existed are still found). None when neither exists."""
    path = ckpt_file(root, model, dataset, mode, kind)
    if os.path.exists(path):
        return path
    flat = os.path.join(root, os.path.basename(path))
    return flat if os.path.exists(flat) else None


def load_state_strict(model, state_dict):
    """Load weights, tolerating only duplicated DRAGON/DualGNN preference aliases."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    def duplicate_alias(key):
        for side in ('v', 't'):
            suffix = f'{side}_preference'
            if key == suffix or key.endswith('.' + suffix):
                if key[:-len(suffix)] + f'{side}_gcn.preference' in state_dict:
                    return True
        return False

    bad = list(missing) + [k for k in unexpected if not duplicate_alias(k)]
    if bad:
        raise RuntimeError(f'{type(model).__name__}: state_dict mismatch: '
                           f'missing={list(missing)}, unexpected={list(unexpected)}')
    return list(unexpected)


def result_file(root, model, dataset, mode):
    """``<root>/<baseline|wrapper>/<Model>-<dataset>-<mode>-result.json``: the finished cell's record, next to its checkpoint."""
    return ckpt_file(root, model, dataset, mode, 'best')[:-len('best.pth')] + 'result.json'


def save_cell_record(root, record):
    """Store a finished cell's record next to its checkpoint (checkpoints outlive ``reports/``)."""
    mode = mode_of(record.get('feature_mode'))
    path = result_file(root, record['model'], record['dataset'], mode)
    if not os.path.isdir(os.path.dirname(path)):
        return None
    rec = {k: v for k, v in record.items() if not k.startswith('_')}
    with atomic_open(path) as f:
        json.dump(rec, f, indent=2)
    return path


def recover_record(root, model, dataset, mode):
    """Record of a finished cell whose entry is missing from ``reports/`` (sources 4 and 5 of the module doc), or None.
    A record rebuilt from the checkpoint is stored as ``-result.json`` so the checkpoint is read only once."""
    mode = mode_of(mode)
    stored = _read_json(result_file(root, model, dataset, mode))
    if isinstance(stored, dict) and is_done(stored):
        return dict(stored, feature_mode=mode, _source='checkpoint folder')
    best = find_ckpt(root, model, dataset, mode, 'best')
    if best is None or find_ckpt(root, model, dataset, mode, 'latest') is not None:
        return None                                    # never trained, or still mid-run / interrupted
    try:
        import torch
        ck = torch.load(best, map_location='cpu', weights_only=False)
        test, valid = ck['best_test_upon_valid'], ck['best_valid_result']
        f = lambda d, k: round(float(d.get(k, 0.0)), 4)
        rec = {'dataset': str(dataset).lower(), 'model': model, 'feature_mode': mode, 'epochs': 'n/a',
               'time_taken': '-', 'time_sec': 0.0, 'best_valid_r20': f(valid, 'recall@20'),
               'recall@10': f(test, 'recall@10'), 'recall@20': f(test, 'recall@20'), 'recall@50': f(test, 'recall@50'),
               'ndcg@10': f(test, 'ndcg@10'), 'ndcg@20': f(test, 'ndcg@20'), 'ndcg@50': f(test, 'ndcg@50'),
               'precision@20': f(test, 'precision@20'), 'map@20': f(test, 'map@20'), 'status': '✓ CONVERGED'}
        if ck.get('config', {}).get('protocol') == 'sequential':
            if not test:
                return None  # finished training but the one final test pass has not been saved
            rec['protocol'] = 'sequential'
            rec['sequence_signature'] = ck['config']['sequence_signature']
            rec['run_group'] = ck['config'].get('run_group', 'default')
    except Exception:
        return None
    if is_done(rec):
        save_cell_record(root, rec)
        return dict(rec, _source='checkpoint')
    return None


def _hms(text):
    try:
        parts = [int(x) for x in text.strip().split(':')]
    except ValueError:
        return 0
    sec = 0
    for p in parts:
        sec = sec * 60 + p
    return sec


def _read_json(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def parse_report(path, mode):
    """Records of the first (main) table of a report written by ``render_benchmark_markdown``."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
    except OSError:
        return []
    body = text.split('<tbody>', 1)
    if len(body) < 2:
        return []
    body = body[1].split('</tbody>', 1)[0]  # the "vs baseline" table further down is not a result table
    out, dataset = [], None
    for row in _ROW.findall(body):
        cells = [re.sub(r'\s+', ' ', _TAG.sub('', c)).strip() for c in _CELL.findall(row)]
        if len(cells) == 11:  # the first row of a dataset carries its (row-spanned) name
            dataset, cells = cells[0].lower(), cells[1:]
        if len(cells) != 10 or not dataset:
            continue
        model, epochs, took = cells[0], cells[1], cells[2]
        try:
            r10, r20, r50, n10, n20, n50 = (float(x) for x in cells[3:9])
        except ValueError:
            continue
        out.append({'dataset': dataset, 'model': model, 'epochs': epochs, 'time_taken': took, 'time_sec': _hms(took),
                    'best_valid_r20': r20, 'recall@10': r10, 'recall@20': r20, 'recall@50': r50,
                    'ndcg@10': n10, 'ndcg@20': n20, 'ndcg@50': n50, 'precision@20': 0.0, 'map@20': 0.0,
                    'status': cells[9], 'feature_mode': mode})
    return out


def load_results(reports_dir, mode):
    """-> {(dataset.lower(), model.lower()): record} for one mode, merged over the three sources (see the module doc)."""
    mode = mode_of(mode)
    found = {}

    def add(records, source):
        for r in records or []:
            try:
                key = (str(r['dataset']).lower(), str(r['model']).lower())
            except (KeyError, TypeError):
                continue
            if key not in found:
                found[key] = dict(r, feature_mode=mode, _source=source)

    add(_read_json(os.path.join(reports_dir, json_stem(mode) + '.json')), 'json')
    history = _read_json(os.path.join(reports_dir, 'benchmark_history.json')) or []
    add([r for r in history if str(r.get('feature_mode', 'raw')).lower() == mode], 'history')
    add(parse_report(os.path.join(reports_dir, stem(mode) + '.md'), mode), 'report')
    return found


def is_done(record):
    """A usable finished result (not failed/skipped, non-zero recall)."""
    try:
        if not record or record.get('status') not in OK_STATUS:
            return False
        score = float(record.get('recall@20', 0.0))
        return isfinite(score) and (score > 0.0 or record.get('protocol') == 'sequential')
    except (TypeError, ValueError):
        return False


def save_mode_json(reports_dir, mode, records):
    """Write ``reports/<json_stem>.json`` (``baseline_results.json`` / ``<wrapper>_results.json``) with the records of
    one mode, sorted by dataset and model. Returns the path, or None when there is nothing to write."""
    mode = mode_of(mode)
    rows = [{k: v for k, v in r.items() if not k.startswith('_')} for r in records
            if str(r.get('feature_mode', 'raw')).lower() == mode]
    if not rows:
        return None
    path = os.path.join(reports_dir, json_stem(mode) + '.json')
    with atomic_open(path) as f:
        json.dump(sorted(rows, key=lambda r: (r['dataset'].lower(), r['model'].lower())), f, indent=2)
    return path
