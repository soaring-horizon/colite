import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('navi_fetch',ROOT/'dev/script/fetch_navi_subset.py')
fetch=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


class SubsetSelectionTest(unittest.TestCase):
    def archive(self):
        data=io.BytesIO()
        with tarfile.open(fileobj=data,mode='w:gz') as archive:
            for obj,scene in [('old','multiview-01'),('alpha','multiview-02'),
                              ('alpha','multiview-01'),('beta','multiview-05'),('gamma','multiview-01')]:
                records=[{'filename':f'{i:03}.jpg'} for i in range(3)]
                files={'annotations.json':json.dumps(records).encode(),
                       **{f'images/{r["filename"]}':b'fixture' for r in records}}
                for name,payload in files.items():
                    info=tarfile.TarInfo(f'navi_v1.0/{obj}/{scene}/{name}')
                    info.size=len(payload)
                    archive.addfile(info,io.BytesIO(payload))
        response=io.BytesIO(data.getvalue())
        response.headers={'ETag':'test-archive','Content-Range':f'bytes 0-{len(data.getvalue())-1}/{len(data.getvalue())}'}
        return response

    def run_fetch(self,extra):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'subset'
            with patch.object(sys,'argv',['fetch','--output',str(output),'--max-mib','1',*extra]), \
                 patch.object(fetch.urllib.request,'urlopen',return_value=self.archive()), \
                 patch('builtins.print'):
                fetch.main()
            report=json.loads((output/'download_manifest.json').read_text())
            self.assertTrue(report['complete'])
            self.assertLessEqual(report['downloaded_bytes'],1048576)
            return report

    def test_distinct_objects_and_archive_order_are_fixed_before_results(self):
        report=self.run_fetch(['--objects','2','--scenes-per-object','1','--exclude-object','old'])
        self.assertEqual(set(report['scenes']),{'alpha/multiview-02','beta/multiview-05'})
        self.assertEqual(report['excluded_objects'],['old'])
        self.assertTrue(all(s['num_images']==3 for s in report['scenes'].values()))

    def test_original_global_scene_selection_remains_available(self):
        report=self.run_fetch(['--scenes','3'])
        self.assertEqual(set(report['scenes']),{'old/multiview-01','alpha/multiview-02','alpha/multiview-01'})


if __name__=='__main__':
    unittest.main()
