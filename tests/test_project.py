import csv, tempfile, unittest, runpy, sys, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import yaml
from src import engine, cain
from src.datasets import load, manifest
from src.metrics import binary_metrics
from src.models import UNet
from src.refinement import entropy,apply,dynamic_cgbpe
from src.preprocess import wall

torch.set_num_threads(2)


def cli(script,*args):
    with patch.object(sys,'argv',[script,*map(str,args)]):
        try:
            runpy.run_path(script,run_name='__main__')
        except SystemExit as e:
            if e.code:
                raise


def fixture(root,task):
    shape=(35,39) if task=='cubs' else (21,23,19)
    rng=np.random.default_rng(42)
    rows=[]
    for i in range(6):
        x=rng.random(shape,dtype=np.float32)
        y=np.zeros_like(x,dtype=np.uint8)
        y[6:13,5:17]=3
        r=dict(case_id=f'c{i}',subject_id=f'0{i}',expert='sim',modality='US',
               annotation='manual',release='synthetic',split='')
        if task=='cubs':
            np.save(root/f'{i}.npy',x)
            np.save(root/f'm{i}.npy',y>0)
            r.update(image=f'{i}.npy',wall_mask=f'm{i}.npy',pixel_spacing_mm='0.2;0.1')
        else:
            for k,d in [('x',x),('m',y)]:
                np.savez(root/f'{k}{i}.npz',data=d,affine_mm=np.diag([-.3,.4,1.2,1]))
            r.update(image=f'x{i}.npz',label=f'm{i}.npz',label_id='3',target='common_carotid')
        rows.append(r)
    path=root/'original.csv'
    engine.write_csv(path,rows)
    cli('scripts/make_splits.py','--manifest',path,'--out',root/'split.csv')
    return root/'split.csv'


class Tests(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(float(entropy(np.ones((3,1))/3)[0]),1)
        self.assertEqual(entropy(np.array([[1.],[0.]])).item(),0)
        with self.assertRaises(ValueError):
            entropy(np.ones((2,5)))

    def test_adaptation_and_identity(self):
        params=[]
        for dim in (2,3):
            shape=(20,)*dim
            x=np.random.default_rng(2).random(shape,dtype=np.float32)
            for v in (.01,.45):
                q=np.where(np.indices(shape)[0]<10,v,1-v)
                p=np.stack([q,1-q])
                out,st,pan=apply(x*v,p,(1,)*dim,lambda z:1-p)
                region=pan[3]
                self.assertTrue(region.any() and not region.all())
                self.assertTrue(np.array_equal(out[:,~region],p[:,~region]))
                self.assertTrue(np.array_equal(out[:,region],1-p[:,region]))
                self.assertTrue(np.array_equal(pan[4][~region],(x*v)[~region]))
                self.assertTrue(pan[4].min()>=0 and pan[4].max()<=v)
                params.append(st)
            for k in ('threshold','strength','iterations','conductance','radius'):
                self.assertNotEqual(params[-1][k],params[-2][k])
            self.assertFalse(dynamic_cgbpe(x,np.ones_like(p)/2,(1,)*dim)[1].any())

    def test_metrics(self):
        a=np.zeros((5,6),bool)
        b=a.copy()
        self.assertEqual(binary_metrics(a,b)['dice'],1)
        a[2,2]=True
        self.assertTrue(np.isnan(binary_metrics(a,b)['hd95']))
        b[2,3]=True
        m=binary_metrics(a,b,(1,2))
        self.assertEqual((m['assd'],m['hd95'],m['surface_dice']),(2,2,0))
        self.assertEqual(binary_metrics(a,b)['surface_dice'],1)
        self.assertEqual(binary_metrics(a,a)['iou'],1)

    def test_contours(self):
        a=np.array([[1,2],[6,2]])
        b=np.array([[7,4],[3,4]])
        y=wall(a,b,(9,9))
        self.assertEqual((y>0).sum(),12)
        self.assertTrue((y[:,:3]==-100).all())
        with self.assertRaises(ValueError):
            wall(b,a,(9,9))

    def test_cain(self):
        m=np.ones((3,4,5),int)
        p=cain.classes(m*0,m)
        self.assertEqual(cain.evaluate(p,p*0,(1,2,3))['vwv_error_mm3'],360)
        with self.assertRaises(ValueError):
            cain.classes(m,m*0)

    def test_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            path=fixture(Path(d),'cubs')
            rows=manifest(path)
            for r in rows:
                r['subject_id']='shared'
            engine.write_csv(path,rows)
            with self.assertRaisesRegex(ValueError,'leakage'):
                manifest(path)

    def test_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            r=manifest(fixture(Path(d),'segthy'))[0]
            with self.assertRaises(ValueError):
                load(dict(r,label_id='2'),'segthy')
            np.savez(r['label'],data=np.zeros((21,23,19)),affine_mm=np.eye(4))
            with self.assertRaisesRegex(ValueError,'Grid'):
                load(r,'segthy')

    def test_nifti_roundtrip(self):
        try:
            import nibabel as nib
        except ImportError:
            self.skipTest('nibabel unavailable')
        from src.io import volume
        with tempfile.TemporaryDirectory() as d:
            v=nib.Nifti1Image(np.ones((5,6,7)),np.diag([-.5,1,2,1]))
            v.header.set_xyzt_units('mm')
            path=Path(d)/'v.nii.gz'
            nib.save(v,path)
            self.assertEqual(volume(path)[2],(.5,1.,2.))

    def test_odd_shapes(self):
        for shape in ((11,9),(11,13,9)):
            model=UNet(len(shape),1,3)
            self.assertEqual(model(torch.ones(1,1,*shape)).shape,(1,3,*shape))

    def test_variable_batch(self):
        batch=[(torch.ones(1,n,12),torch.ones(1,n,12,dtype=torch.long),'a',None) for n in (15,20)]
        x,y,_,_=engine._pad_collate(batch)
        self.assertTrue((y[0,:,15:]==-100).all())
        self.assertTrue(torch.isfinite(engine.DiceCELoss()(torch.cat([x,x],1),y[:,0])))

    def smoke(self,task):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path=fixture(root,task)
            common=['--task',task,'--manifest',path]
            cli('scripts/inspect_dataset.py',*common,'--out',root/'checks')
            self.assertEqual(len(list((root/'checks').glob('*.png'))),6)
            cfg=yaml.safe_load(Path('configs/experiment.yaml').read_text())
            cfg[task]=dict(base=1,patch=[32,32] if task=='cubs' else [20,24,20])
            cfg.update(epochs=2,batch_size=2)
            config=root/'settings.yaml'
            config.write_text(yaml.safe_dump(cfg))
            args=[*common,'--device','cpu','--config',config]
            run=root/'train'
            cli('train.py',*args,'--out',run)
            if task=='cubs':
                other=root/'resume'
                original=engine.save
                def stop(state,path):
                    original(state,path)
                    if path.name=='last.pt':
                        raise InterruptedError
                with patch.object(engine,'save',stop),self.assertRaises(InterruptedError):
                    cli('train.py',*args,'--out',other)
                cli('train.py',*args,'--out',other,'--resume')
                def weights(folder):
                    return torch.load(folder/'last.pt',weights_only=True)['model']
                a,b=weights(run),weights(other)
                self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
            out=root/'results'
            cli('compare.py',*common,'--device','cpu','--checkpoint',run/'best.pt','--out',out)
            with (out/'per_case_metrics.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(sorted(r['method'] for r in rows),list('ABCD'))
            self.assertEqual(len({r['subject_id'] for r in rows}),1)
            self.assertEqual(len(list((out/'panels').glob('*.png'))),2)

    def test_cubs(self):
        self.smoke('cubs')

    def test_segthy(self):
        self.smoke('segthy')
