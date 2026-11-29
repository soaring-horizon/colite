from contextlib import closing
from pathlib import Path
import sys
import unittest
import sqlite3
import tempfile

try:
    import numpy as np
except ImportError:
    raise SystemExit(77)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'dev/script'))
from analyze_navi_frontend import fundamental, sampson_distance, workspace_frontend, database_frontend
from colite_workspace_features import write_feature
from colite_workspace_geometry import write_geometries


class ReferenceEpipolarTest(unittest.TestCase):
    def record(self, rotation=None, translation=None):
        return dict(rotation=(np.eye(3) if rotation is None else rotation).tolist(),
                    translation=[0,0,0] if translation is None else translation,
                    focal=100, width=100, height=100)

    def test_pixel_distance_and_zero_baseline(self):
        first, second = self.record(), self.record(translation=[-1,0,0])
        f = fundamental(first,second)
        a = np.array([[40.,30.], [50.,60.]])
        b = a + [-10.,0.]
        np.testing.assert_allclose(sampson_distance(f,a,b),0,atol=1e-12)
        np.testing.assert_allclose(sampson_distance(f,a,b+[0,4]),4/np.sqrt(2),atol=1e-12)
        self.assertIsNone(fundamental(first,first))

    def test_world_to_camera_rotation_and_scale(self):
        angle=.3
        r=np.array([[np.cos(angle),0,np.sin(angle)], [0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        first,second=self.record(),self.record(r,[-1,.2,.1])
        xyz=np.array([[-.4,.3,4], [.5,-.2,5], [.7,.4,7]])
        p1=xyz[:,:2]/xyz[:,2:3]*100+50
        camera2=xyz@r.T+second['translation']
        p2=camera2[:,:2]/camera2[:,2:3]*100+50
        f=fundamental(first,second)
        np.testing.assert_allclose(sampson_distance(f,p1,p2),0,atol=1e-10)
        scaled=dict(second,translation=(np.asarray(second['translation'])*1000).tolist())
        np.testing.assert_allclose(f,fundamental(first,scaled),atol=1e-12)

    def test_frontend_formats_agree_on_reconstruction_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'features').mkdir()
            (root / 'matches').mkdir()
            (root / 'images.tsv').write_text(''.join(f'{i}\t1\t{i}.jpg\tunused\n' for i in range(1, 6)))
            (root / 'matches/raw_matches.tsv').write_text('')
            xy = np.arange(16, dtype='<f4').reshape(8, 2)
            keypoints = np.c_[xy, np.ones((8, 1)), np.zeros((8, 2))].astype('<f4')
            for i in range(1, 6):
                write_feature(root / 'features' / f'{i}.bin', keypoints, np.zeros((8, 128), dtype='<f4'), 0)
            matches = np.array([[0, 1], [2, 3]], dtype='<u4')
            records = [dict(pair=(1, second), config=config, angle=-1, F=None, E=None, H=None,
                            pose=None, matches=matches) for second, config in ((2, 2), (3, 7), (4, 8), (5, 9))]
            write_geometries(root / 'matches/verified_matches.tsv', records)
            with closing(sqlite3.connect(root / 'source.db')) as db, db:
                db.executescript('CREATE TABLE images(image_id,name); CREATE TABLE keypoints(image_id,rows,cols,data);'
                                 'CREATE TABLE matches(pair_id,rows,cols,data);'
                                 'CREATE TABLE two_view_geometries(pair_id,rows,cols,data,config);')
                for i in range(1, 6):
                    db.execute('INSERT INTO images VALUES(?,?)', (i, f'{i}.jpg'))
                    db.execute('INSERT INTO keypoints VALUES(?,8,2,?)', (i, xy.tobytes()))
                for record in records:
                    db.execute('INSERT INTO two_view_geometries VALUES(?,2,2,?,?)',
                               (2147483647 + record['pair'][1], matches.tobytes(), record['config']))
            w = workspace_frontend(root)
            d = database_frontend(root / 'source.db')
            self.assertEqual(set(w[2]['verified']), {(1, 2), (1, 4)})
            self.assertEqual(set(w[2]['verified']), set(d[2]['verified']))
            for pair in w[2]['verified']:
                np.testing.assert_array_equal(w[2]['verified'][pair], d[2]['verified'][pair])

    def test_database_empty_keypoint_blob_remains_an_empty_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.db'
            with closing(sqlite3.connect(path)) as db, db:
                db.executescript('CREATE TABLE images(image_id,name); CREATE TABLE keypoints(image_id,rows,cols,data);'
                                 'CREATE TABLE matches(pair_id,rows,cols,data);'
                                 'CREATE TABLE two_view_geometries(pair_id,rows,cols,data,config);'
                                 "INSERT INTO images VALUES(1,'empty.jpg'); INSERT INTO keypoints VALUES(1,0,4,NULL);")
            names, xy, stages = database_frontend(path)
            self.assertEqual(names, {1: 'empty.jpg'})
            self.assertEqual(xy[1].shape, (0, 2))
            self.assertEqual(stages, {'raw': {}, 'verified': {}})


if __name__=='__main__':
    unittest.main()
