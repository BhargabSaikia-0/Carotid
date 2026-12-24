import unittest,tempfile,csv
from pathlib import Path
import numpy as np
import app
from src.engine import summarize
from src.datasets import manifest
from test_project import fixture,cli
from src.engine import write_csv
from src.refinement import dynamic_cgbpe
from src.metrics import binary_metrics


class Checks(unittest.TestCase):
    def test_no_proxy(self):
        with self.assertRaises(ValueError):
            app.command('mri','train')
        self.assertIn('compare.py',app.command('segthy','compare'))
        self.assertIn('--resume',app.command('cubs','resume'))

    def test_bad_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            path=fixture(Path(folder),'cubs')
            rows=manifest(path)
            rows[0]['annotation']='network_results'
            write_csv(path,rows)
            with self.assertRaises(ValueError):
                manifest(path)
            rows[0]['annotation']='manual'
            rows[1]['image']=rows[0]['image']
            write_csv(path,rows)
            with self.assertRaises(ValueError):
                manifest(path)

    def test_noise(self):
        x=np.ones((50,50),np.float32)*.2
        x[:,25:]=.8
        p=np.stack([1-x,x])
        for noise in (0.,.015,.10,.2):
            z=np.clip(x+np.random.default_rng(2).normal(0,noise,x.shape),0,1).astype('f')
            u,reg,stats=dynamic_cgbpe(z,p,(.1,.2))
            self.assertTrue(np.isfinite(u).all())
            self.assertTrue(np.array_equal(u[~reg],z[~reg]))
            self.assertTrue(u.min()>=0 and u.max()<=1)

    def test_ignored(self):
        a=np.zeros((8,9),bool)
        a[2:6,4:6]=True
        b=a.copy()
        b[:,0]=True
        valid=np.ones_like(b)
        valid[:,0]=False
        m=binary_metrics(a,b,valid=valid)
        self.assertEqual((m['dice'],m['assd']),(1,0))

    def test_summary(self):
        with tempfile.TemporaryDirectory() as d:
            rows=[]
            for key,val in [('s1',.2),('s1',.4),('s2',.9)]:
                for m in 'ABCD':
                    rows.append(dict(subject_id=key,unit='mm',method=m,dice=val,iou=val,
                                     seconds=1,selected_fraction=0,assd=1,hd95=1,surface_dice=.4))
            summarize(rows,Path(d),42)
            with (Path(d)/'summary.csv').open() as f:
                r=next(csv.DictReader(f))
            self.assertAlmostEqual(float(r['mean']),.6)
            self.assertEqual(float(r['high95']),0)

