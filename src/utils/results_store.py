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

Checkpoints are kept per mode: ``saved/baseline/`` for the raw backbones, ``saved/<wrapper>/`` for a wrapper
(``+`` -> ``_``); see ``ckpt_file`` / ``find_ckpt``.
"""
import json
import os
import re

OK_STATUS = ('✓ CONVERGED', '✓ COMPLETED')
_CELL = re.compile(r'<td[^>]*>(.*?)</td>', re.S)
_ROW = re.compile(r'<tr[^>]*>(.*?)</tr>', re.S)
_TAG = re.compile(r'<[^>]+>')


def mode_of(wrapper):
    return (wrapper or 'raw').lower()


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


def find_ckpt(root, model, dataset, mode, kind='best'):
    """Existing checkpoint of a cell: the subfolder layout first, then the old flat ``<root>/<name>.pth`` (so
    checkpoints written before the subfolders existed are still found). None when neither exists."""
    path = ckpt_file(root, model, dataset, mode, kind)
    if os.path.exists(path):
        return path
    flat = os.path.join(root, os.path.basename(path))
    return flat if os.path.exists(flat) else None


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
        return (record is not None and record.get('status') in OK_STATUS and float(record.get('recall@20', 0.0)) > 0.0)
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
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(sorted(rows, key=lambda r: (r['dataset'].lower(), r['model'].lower())), f, indent=2)
    os.replace(tmp, path)
    return path
