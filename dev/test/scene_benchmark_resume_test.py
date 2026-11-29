import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

if not Path('/usr/bin/time').is_file():
    raise SystemExit(77)
try:
    import numpy
except ImportError:
    raise SystemExit(77)

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'dev/script'))
from benchmark_scene_colmap import command


class SceneBenchmarkResumeTest(unittest.TestCase):
    def test_success_is_measured_once_and_argument_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            marker=folder/'counter'
            argv=[sys.executable,'-c',
                  'from pathlib import Path; import sys; p=Path(sys.argv[1]); p.write_text(p.read_text()+"x" if p.exists() else "x")',str(marker)]
            first=command(folder,'stage',argv,os.environ,10)
            second=command(folder,'stage',argv,os.environ,10,resume=True)
            self.assertEqual(marker.read_text(),'x')
            self.assertEqual(first,second)
            self.assertIn('Maximum resident set size (kbytes)',first['resources'])
            with self.assertRaises(ValueError):
                command(folder,'stage',[sys.executable,'-c','pass'],os.environ,10,resume=True)

    def test_failed_attempt_is_preserved_and_not_reused_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            failed=command(folder,'stage',[sys.executable,'-c','raise SystemExit(3)'],os.environ,10)
            self.assertEqual(failed['returncode'],3)
            successful=command(folder,'stage',[sys.executable,'-c','pass'],os.environ,10,resume=True)
            self.assertEqual(successful['returncode'],0)
            self.assertEqual(json.loads((folder/'stage.attempt_1.json').read_text())['returncode'],3)
            self.assertTrue((folder/'stage.attempt_1.stderr.log').is_file())


if __name__=='__main__':
    unittest.main()
