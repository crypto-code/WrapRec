"""Shared checks for pairing checkpoint scores with published benchmark rows."""

from math import isclose
import re

from utils.results_store import OK_STATUS


METRICS = ('recall@20', 'ndcg@20')
# Reports are rounded to four decimals. Allow small differences when rescoring.
SCORE_TOLERANCE = 1.5e-4


def reported_epoch(record):
    match = re.fullmatch(r'(\d+)/\d+', str(record.get('epochs', '')))
    return int(match[1]) if match else None


def metric_differences(expected, actual):
    differences = []
    for name in METRICS:
        saved, scored = expected.get(name), actual.get(name)
        if saved is not None and scored is not None:
            saved, scored = float(saved), float(scored)
            if not isclose(saved, scored, rel_tol=0, abs_tol=SCORE_TOLERANCE):
                differences.append(f'{name} (expected {saved:.4f}, got {scored:.4f})')
    return differences


def has_paired_scores(row):
    return row.get('status') in (None, 'scored') and all(row.get(name) for name in METRICS)


def report_mismatch(row, baseline, wrapped):
    """Return a reason if a saved test comparison no longer matches the report."""
    if row.get('split', 'test') != 'test':
        return None
    epochs = row.get('best_epochs', {})
    for side, label, record in (('base', 'Baseline', baseline), ('treat', 'Wrapper', wrapped)):
        if not record or record.get('status') not in OK_STATUS:
            continue
        expected_epoch, actual_epoch = reported_epoch(record), epochs.get(side)
        if expected_epoch is not None and actual_epoch is not None and expected_epoch != actual_epoch:
            return f'{label} report selects epoch {expected_epoch}, but the paired test used epoch {actual_epoch}.'
        scores = {name: (row.get(name) or {}).get(side) for name in METRICS}
        differences = metric_differences(record, scores)
        if differences:
            return f'{label} paired scores differ from the report: {", ".join(differences)}.'
    return None
