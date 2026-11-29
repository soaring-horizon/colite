import sys
from pathlib import Path
import unittest

try:
    import numpy as np
except ImportError:
    raise SystemExit(77)

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'dev/script'))
from analyze_scene_colmap import fit_centers,geodetic_ecef,parse_ba_solves


class SceneComparisonTest(unittest.TestCase):
    def test_known_similarity_and_planar_flight(self):
        points=np.array([[0.,0.,0.],[2,0,0],[0,3,0],[2,3,0]])
        theta=.7
        r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
        target=2.7*points@r.T+[100,-20,30]
        fit=fit_centers(points,target)
        self.assertTrue(fit['valid'])
        self.assertAlmostEqual(fit['scale'],2.7)
        self.assertLess(fit['rmse'],1e-12)
        self.assertAlmostEqual(np.linalg.det(fit['rotation']),1.0)

    def test_degenerate_and_nonfinite_centers(self):
        self.assertFalse(fit_centers([[0,0,0],[1,0,0]],[[0,0,0],[1,0,0]])['valid'])
        points=[[0,0,0],[1,0,0],[2,0,0]]
        self.assertFalse(fit_centers(points,points)['valid'])
        with self.assertRaises(ValueError):
            fit_centers([[0,0,0],[1,0,0],[0,1,float('nan')]],points)

    def test_wgs84_equator_and_pole(self):
        np.testing.assert_allclose(geodetic_ecef(0,0,0),[6378137,0,0],atol=1e-6)
        np.testing.assert_allclose(geodetic_ecef(90,0,0),[0,0,6356752.314245],atol=1e-6)

    def test_solver_intervals_do_not_count_unpaired_logs(self):
        log='\n'.join(['I1021 23:59:59.500000 1 local_bundle_adjuster.cpp:732] Local BA begin: root=7',
                        'I1022 00:00:01.000000 1 local_bundle_adjuster.cpp:737] Local BA end: root=7',
                        'I1022 00:00:02.000000 1 global_bundle_adjuster.cpp:635] Global BA begin: images=127',
                        'I1022 00:00:05.000000 1 global_bundle_adjuster.cpp:639] Global BA end: success',
                        'I1022 00:00:06.000000 1 global_bundle_adjuster.cpp:635] Global BA begin: interrupted'])
        profile=parse_ba_solves(log)
        self.assertEqual(profile['summary']['local'],dict(calls=1,seconds=1.5))
        self.assertEqual(profile['summary']['global'],dict(calls=1,seconds=3.0))
        self.assertEqual(profile['unmatched_boundaries'],1)


if __name__=='__main__':
    unittest.main()
