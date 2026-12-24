import tempfile,csv
from pathlib import Path
from argparse import Namespace
import torch,numpy as np
from src.engine import train,compare,write_csv
from prepare import prepare
from src.dual import target
from src.datasets import manifest

torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)
    src=[]
    reviews=[]
    for j,split in enumerate(['train','train','val','test']):
        key='sim'+str(j)
        np.save(d/(key+'.npy'),np.random.default_rng(j).random((46,51),dtype=np.float32))
        src.append(dict(case_id=key,subject_id=key,split=split,image=key+'.npy',pixel_spacing_mm='.1',release='synthetic'))
        path=d/(key+'.csv')
        path.write_text('x,upper_outer,upper_inner,lower_inner,lower_outer\n5,7,10,28,32\n44,9,12,30,34\n')
        reviews.append(dict(case_id=key,contours=path.name,expert='synthetic',source='independent',status='expert_approved'))
    write_csv(d/'orig.csv',src)
    write_csv(d/'reviews.csv',reviews)
    prepare(d/'orig.csv',d/'reviews.csv',d/'dual.csv')
    assert set(np.unique(target(path,(46,51))))=={-100,0,1,2,3}
    rows=manifest(d/'dual.csv')
    for k,v in [('status','candidate'),('source','corrected')]:
        bad=[r.copy() for r in rows]
        bad[-1][k]=v
        write_csv(d/'bad.csv',bad)
        try:manifest(d/'bad.csv')
        except ValueError:pass
        else:raise AssertionError(k)
    args=Namespace(task='cubs',device='cpu',manifest=d/'dual.csv',config='configs/experiment.yaml',
        epochs=1,batch_size=1,resume=False,out=d/'run')
    train(args)
    args.checkpoint=args.out/'best.pt'
    args.out=d/'results'
    compare(args)
    with (args.out/'per_case_metrics.csv').open() as f:
        assert {(r['region'],r['method']) for r in csv.DictReader(f)}=={(k,m) for k in ['upper','lumen','lower'] for m in 'ABCD'}
    print('PASS: 4 classes, ignored columns, review gates, training, 12 region/arm results')
