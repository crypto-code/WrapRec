import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]

WORKER = '''
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ALL_MODELS = ['BPR', 'LightGCN', 'VBPR']

def parse_list_arg(values):
    return [part for value in values for part in value.split(',') if part]

def wait_for(name):
    deadline = time.monotonic() + 10
    while not Path(name).exists():
        if time.monotonic() > deadline:
            raise RuntimeError(f'Worker never started: {name}')
        time.sleep(.025)

if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('-m', required=True)
    model = cli.parse_known_args()[0].m
    Path(model + '.started').touch()
    if os.environ.get('TEST_INTERRUPT'):
        stopped = False
        def stop_worker(*_):
            global stopped
            stopped = True
        signal.signal(signal.SIGTERM, stop_worker)
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        Path('child.ready').write_text(str(child.pid))
        child.wait()
        if stopped:
            Path(model + '.reaped').touch()
    elif model == 'BPR':
        # The next cell must start while this one still occupies its slot.
        wait_for('VBPR.started')
    elif model == 'LightGCN':
        # Both of the first two cells must have started before one can finish.
        wait_for('BPR.started')
        time.sleep(.25)
        Path('slot.released').touch()
        sys.exit(7)
    elif not Path('slot.released').exists():
        raise RuntimeError('A third cell started before a slot became available')
'''


@unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires the Bash launchers')
class ParallelQueueTest(unittest.TestCase):
    def setUp(self):
        if int(subprocess.check_output(['bash', '-c', 'printf "%s" "${BASH_VERSINFO[0]}"'])) < 4:
            self.skipTest('requires Bash 4 or newer')
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        for name in ('run_baseline.sh', 'scripts/run_queue.py', 'src/utils/file_io.py'):
            target = self.repo / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        (self.repo / 'main.py').write_text(WORKER)
        self.env = dict(os.environ, VIRTUAL_ENV=sys.prefix)
        self.env.pop('TEST_INTERRUPT', None)

    def launch(self, *args):
        return subprocess.Popen(['bash', 'run_baseline.sh', '--no-dashboard', *args], cwd=self.repo,
                                env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_fills_a_free_slot_after_a_failed_worker(self):
        with self.launch('-j2', '-m', 'bpr BPR LightGCN VBPR', '-d', 'wrapper_demo') as launcher:
            output, _ = launcher.communicate(timeout=20)
        self.assertEqual(launcher.returncode, 1, output)
        self.assertIn('FAILED wrapper_demo/LightGCN (exit 7)', output)
        self.assertIn('Finished wrapper_demo/BPR', output)
        self.assertIn('Finished wrapper_demo/VBPR', output)
        self.assertEqual(len(list(self.repo.glob('log/queue-*/*.log'))), 3)

    def test_interrupt_reaps_the_worker_and_its_subprocess(self):
        self.env['TEST_INTERRUPT'] = '1'
        with self.launch('--jobs=1', '-m', 'BPR VBPR', '-d', 'wrapper_demo') as launcher:
            try:
                ready = self.repo / 'child.ready'
                deadline = time.monotonic() + 10
                while (not ready.exists() or ready.stat().st_size == 0) and time.monotonic() < deadline:
                    time.sleep(0.025)
                self.assertTrue(ready.exists())
                launcher.send_signal(signal.SIGINT)
                output, _ = launcher.communicate(timeout=10)
            finally:
                if launcher.poll() is None:
                    launcher.terminate()
                    launcher.wait(timeout=10)
        self.assertEqual(launcher.returncode, 130, output)
        self.assertTrue((self.repo / 'BPR.reaped').exists())
        self.assertFalse((self.repo / 'VBPR.started').exists())
        with self.assertRaises(ProcessLookupError):
            os.kill(int(ready.read_text()), 0)
