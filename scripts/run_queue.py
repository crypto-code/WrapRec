"""Run the launchers' model/dataset cells with a bounded number of workers."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from main import ALL_MODELS, SEQUENTIAL_MODELS, parse_list_arg
from utils.file_io import atomic_open
from utils.results_store import artifact_scope


def queue_cells(models, datasets):
    canonical = {model.lower(): model for model in ALL_MODELS + SEQUENTIAL_MODELS}
    seen = set()
    for dataset in parse_list_arg(datasets.split()):
        for name in parse_list_arg(models.split()):
            model = canonical.get(name.lower(), name)
            key = (dataset.lower(), model.lower())
            if key not in seen:
                seen.add(key)
                yield {'dataset': dataset, 'model': model, 'key': f'{dataset}/{model}'}


def signal_workers(workers, signum):
    for worker in workers:
        try:
            os.killpg(worker.pid, signum)
        except ProcessLookupError:
            pass


def stop_workers(workers):
    signal_workers(workers, signal.SIGTERM)
    deadline = time.monotonic() + 5
    for worker in workers:
        try:
            worker.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            signal_workers([worker], signal.SIGKILL)
            worker.wait()
        else:
            # The leader may exit before one of its subprocesses. A surviving
            # child still has the same process group, even after wait() returns.
            signal_workers([worker], signal.SIGKILL)


def hold_dashboard(dashboard, url, keep, interrupted):
    if dashboard.poll() is not None:
        return
    if not sys.stdin.isatty():
        if keep:
            print(f'  Dashboard stays live at {url}. Press Ctrl-C to stop it.', flush=True)
            while not interrupted() and dashboard.poll() is None:
                time.sleep(0.2)
        return

    import termios
    import tty

    print(f'  Dashboard stays live at {url}. Press q or Ctrl-C to stop it.', flush=True)
    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not interrupted() and dashboard.poll() is None:
            if select.select([fd], [], [], 0.2)[0] and os.read(fd, 1).lower() in (b'q', b''):
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)


def run(args, forwarded):
    jobs = list(queue_cells(args.models, args.datasets))
    if not jobs:
        raise ValueError('Select at least one model and dataset')
    limit = min(args.jobs, len(jobs))
    pending = deque(enumerate(jobs, 1))
    active = {}
    failed = []
    requests = []
    dashboard = postprocess = None
    live_dir = None
    log_dir = None
    cancelled = 0
    reports = ROOT / 'reports' / artifact_scope(args.protocol, args.run_group)

    def interrupt(signum, _frame):
        nonlocal cancelled
        cancelled = signum

    handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    env = os.environ.copy()
    for name in ('CRAFT_LIVE_DIR', 'CRAFT_CURVES_DIR', 'CRAFT_SESSION', 'CRAFT_QUEUE',
                 'CRAFT_RUN_PID', 'CRAFT_DEFER_SIGNIFICANCE'):
        env.pop(name, None)

    def publish_queue():
        if live_dir:
            with atomic_open(live_dir / 'run.json') as stream:
                json.dump(manifest, stream)

    try:
        if args.jobs > 1:
            log_root = ROOT / 'log'
            log_root.mkdir(exist_ok=True)
            log_dir = Path(tempfile.mkdtemp(prefix='queue-', dir=log_root))
            print(f'  Worker logs: {log_dir}', flush=True)
        # --live can be forwarded even when the launcher doesn't open the dashboard.
        if not args.no_dashboard or '--live' in forwarded:
            live_root = reports / 'live'
            curves = live_root / 'curves'
            curves.mkdir(parents=True, exist_ok=True)
            live_dir = Path(tempfile.mkdtemp(prefix=f'run-{time.strftime("%Y%m%d-%H%M%S")}-', dir=live_root))
            manifest = {'session': live_dir.name[4:], 'wrapper': args.wrapper or 'raw', 'pid': os.getpid(),
                        'jobs': limit, 'started': time.time(), 'queue': jobs}
            env.update(CRAFT_SESSION=manifest['session'], CRAFT_CURVES_DIR=str(curves))
            publish_queue()
            if not args.no_dashboard:
                with (live_dir / 'dashboard.log').open('w') as log:
                    dashboard = subprocess.Popen(
                        [sys.executable, str(ROOT / 'scripts/dashboard.py'), '--port', str(args.dashboard_port),
                         '--live_dir', str(live_dir), '--curves_dir', str(curves), '--reports-dir', str(reports),
                         '--parent_pid', str(os.getpid())],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                for _ in range(50):
                    try:
                        _, port = (live_dir / 'dashboard.pid').read_text().split()
                        url = f'http://127.0.0.1:{port}'
                        print(f'  Dashboard: {url}', flush=True)
                        break
                    except (OSError, ValueError):
                        if cancelled or dashboard.poll() is not None:
                            break
                        time.sleep(0.1)
                else:
                    stop_workers([dashboard])
                if dashboard.poll() is not None and not cancelled:
                    print('  Dashboard could not start; training will continue.', file=sys.stderr, flush=True)
                    detail = (live_dir / 'dashboard.log').read_text().strip()
                    if detail:
                        print(detail, file=sys.stderr, flush=True)
                    dashboard = None

        while (pending or active) and not cancelled:
            while pending and len(active) < limit and not cancelled:
                number, cell = pending.popleft()
                model, dataset = cell['model'], cell['dataset']
                model_args = subprocess.check_output(
                    ['bash', str(ROOT / 'run_baseline.sh'), '--print-args', model, dataset], cwd=ROOT, text=True)
                cmd = [sys.executable, '-u', str(ROOT / 'main.py'), '-m', model, '-d', dataset,
                       '-e', args.epochs, '--stopping_step', args.stopping_step, '-b', args.batch_size, '--lr', args.lr,
                       '--protocol', args.protocol, '--run-group', args.run_group,
                       *shlex.split(model_args)]
                if args.wrapper:
                    cmd += ['--wrapper', args.wrapper]
                child_env = env.copy()
                request = None
                if live_dir:
                    directory = live_dir / 'workers' / str(number)
                    directory.mkdir(parents=True)
                    child_env['CRAFT_LIVE_DIR'] = str(directory)
                    if args.jobs > 1 and args.wrapper:
                        request = directory / 'significance.json'
                        child_env['CRAFT_DEFER_SIGNIFICANCE'] = str(request)
                if cancelled:
                    break
                print(f'>>> [{number}/{len(jobs)}] Starting {model} on {dataset} ({model_args.strip()})', flush=True)
                log_path = log_dir / f'{number:03d}.log' if log_dir else None
                if log_path:
                    with log_path.open('w') as log:
                        worker = subprocess.Popen([*cmd, *forwarded], cwd=ROOT, env=child_env,
                                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                                  start_new_session=True)
                else:
                    worker = subprocess.Popen([*cmd, *forwarded], cwd=ROOT, env=child_env,
                                              stdin=subprocess.DEVNULL, start_new_session=True)
                active[number] = worker, cell, log_path, request
                cell.update(worker=number, pid=worker.pid, started=time.time())
                publish_queue()

            reaped = False
            for number, (worker, cell, log_path, request) in list(active.items()):
                code = worker.poll()
                if code is None:
                    continue
                reaped = True
                del active[number]
                cell['exit_code'] = code
                publish_queue()
                label = cell['key']
                if code:
                    failed.append(label)
                    print(f'  FAILED {label} (exit {code})' + (f'; see {log_path}' if log_path else ''), flush=True)
                elif log_path:
                    print(f'  Finished {label}; see {log_path}', flush=True)
                if code == 0 and request and request.is_file():
                    requests.append(request)
            if active and not reaped:
                time.sleep(0.1)

        if requests and not cancelled:
            path = log_dir / 'significance.log'
            print(f'  Checking paired significance after training; see {path}', flush=True)
            with path.open('w') as log:
                for request in requests:
                    if cancelled:
                        break
                    cell = json.loads(request.read_text())
                    data_args = ['--data-dir', cell['data_dir']] if 'data_dir' in cell else []
                    postprocess = subprocess.Popen(
                        [sys.executable, '-u', str(ROOT / 'scripts/eval_significance.py'),
                         '--wrapper', cell['wrapper'], '-m', cell['model'], '-d', cell['dataset'],
                         '--checkpoint_dir', cell['checkpoint_dir'], '--device', cell['device'],
                         '--protocol', cell.get('protocol', 'static'), '--run-group', cell.get('run_group', 'default'),
                         *data_args],
                        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                    while not cancelled and postprocess.poll() is None:
                        time.sleep(0.1)
                    if not cancelled:
                        postprocess = None

        if cancelled:
            print('\n  Stopping active jobs.', flush=True)
        elif failed:
            print('  Failed runs: ' + ' '.join(failed), flush=True)
        else:
            print('  All queued runs completed.', flush=True)
        if not cancelled and dashboard is not None:
            hold_dashboard(dashboard, url, args.keep_dashboard, lambda: cancelled)
        return 128 + cancelled if cancelled else int(bool(failed))
    finally:
        stop_workers([entry[0] for entry in active.values()] + ([postprocess] if postprocess else []))
        if dashboard is not None and dashboard.poll() is None:
            stop_workers([dashboard])
        if live_dir:
            shutil.rmtree(live_dir, ignore_errors=True)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', required=True)
    parser.add_argument('--datasets', required=True)
    parser.add_argument('--wrapper', type=lambda s: s.strip().lower())
    parser.add_argument('--protocol', choices=('static', 'sequential'), default='sequential')
    parser.add_argument('--run-group', default='default')
    parser.add_argument('--jobs', '-j', type=int, default=1)
    parser.add_argument('--epochs', default='1000')
    parser.add_argument('--stopping-step', default='15')
    parser.add_argument('--batch-size', default='2048')
    parser.add_argument('--lr', default='0.001')
    parser.add_argument('--no-dashboard', action='store_true')
    parser.add_argument('--dashboard-port', type=int, default=8765)
    parser.add_argument('--keep-dashboard', action='store_true')
    parser.add_argument('forwarded', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be a positive integer')
    if not 0 <= args.dashboard_port <= 65535:
        parser.error('--dashboard-port must be between 0 and 65535')
    try:
        artifact_scope(args.protocol, args.run_group)
    except ValueError as exc:
        parser.error(str(exc))
    return run(args, args.forwarded[1:] if args.forwarded[:1] == ['--'] else args.forwarded)


if __name__ == '__main__':
    sys.exit(main())
