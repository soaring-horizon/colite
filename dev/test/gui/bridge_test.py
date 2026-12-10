"""Run under Linux/WSL: validates cleanup of owned worker groups."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

BRIDGE = Path(__file__).resolve().parents[3] / 'gui' / 'workflow' / 'worker_bridge.py'


class BridgeTest(unittest.TestCase):
    def run_case(self, stale, replace=False):
        with tempfile.TemporaryDirectory(prefix='colite gui ') as folder:
            root = Path(folder)
            control, pidfile = root / 'control', root / 'pid'
            control.write_text('alive')
            script = (
                "import os,time;from pathlib import Path;"
                "assert os.environ.get('COLITE_PROGRESS') == '1';"
                f"Path({str(pidfile)!r}).write_text(str(os.getpid()));time.sleep(30)"
            )
            bridge = subprocess.Popen([sys.executable, str(BRIDGE), '--control', str(control), '--', sys.executable, '-c', script])
            deadline = time.time() + 5
            while not pidfile.exists() and time.time() < deadline:
                time.sleep(.02)
            self.assertTrue(pidfile.exists())
            pid = int(pidfile.read_text())
            if replace:
                temporary_control = control.with_suffix('.tmp')
                control.rename(temporary_control)
                time.sleep(.4)
                self.assertIsNone(bridge.poll())
                temporary_control.write_text('alive')
                temporary_control.replace(control)
            if stale:
                os.utime(control, (time.time() - 20, time.time() - 20))
            else:
                control.write_text('abort')
            self.assertEqual(bridge.wait(timeout=6), 130)
            self.assertFalse(Path('/proc', str(pid)).exists())

    def test_abort(self):
        self.run_case(False)

    def test_lost_desktop(self):
        self.run_case(True)

    def test_control_replacement(self):
        self.run_case(False, replace=True)


if __name__ == '__main__':
    unittest.main()
