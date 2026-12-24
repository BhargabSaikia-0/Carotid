import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
import yaml
from .datasets import manifest, Cases, load
from .models import UNet
from .metrics import binary_metrics
from .training import DiceCELoss, _pad_collate, _foreground_crop, _augment_sample
from .refinement import smooth, apply
from .display import save_panels


def arguments(training):
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--task',choices=['cubs'],required=True)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    if training:
        p.add_argument('--config',default='configs/experiment.yaml')
        p.add_argument('--resume',action='store_true')
        for k,t in [('epochs',int),('batch-size',int),('lr',float),('patience',int),('seed',int)]:
            p.add_argument('--'+k,type=t)
    else:
        p.add_argument('--checkpoint',required=True,type=Path)
    return p.parse_args()


def setup(a):
    rows=manifest(a.manifest)
    signature=hashlib.sha256(a.manifest.read_bytes())
    for r in rows:
        signature.update(r["_image_hash"].encode())
        for key in ("label","li_contour","ma_contour","wall_mask"):
            if r.get(key):
                with open(r[key],"rb") as handle:
                    signature.update(hashlib.file_digest(handle,"sha256").digest())
    digest=signature.hexdigest()
    a.out.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    return rows,digest


@torch.inference_mode()
def predict(model,x,patch,device):
    """CPU accumulation, one window on the accelerator at a time."""
    size=tuple(min(s,n) for s,n in zip(x.shape,patch))
    starts=[]
    weight=np.ones(size,np.float32)
    for axis,(s,n) in enumerate(zip(x.shape,size)):
        starts.append(sorted(set(range(0,s-n+1,max(n//2,1)))|{s-n}))
        shape=[1]*x.ndim
        shape[axis]=n
        weight*=np.maximum(.1,np.hanning(n)).reshape(shape)
    total=np.zeros(x.shape,np.float32)
    acc=np.zeros((model.out_ch,*x.shape),np.float32)
    for start in itertools.product(*starts):
        sl=tuple(slice(i,i+n) for i,n in zip(start,size))
        t=torch.from_numpy(np.ascontiguousarray(x[sl])).to(device)
        prob=model(t[None,None]).softmax(1)[0].cpu().numpy()
        acc[(slice(None),*sl)]+=prob*weight
        total[sl]+=weight
    return acc/total


def save(state,path):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)


def train(a):
    rows,digest=setup(a)
    cfg=yaml.safe_load(Path(a.config).read_text())
    cfg.update(cfg[a.task])
    for k in ('batch_size','lr','epochs','seed','patience'):
        if getattr(a,k,None) is not None:
            cfg[k]=getattr(a,k)
    dim=2 if a.task=='cubs' else 3
    if len(cfg['patch'])!=dim or min(*cfg['patch'],cfg['epochs'],cfg['patience'],cfg['batch_size'],cfg['lr'])<=0:
        raise ValueError('Invalid configuration')
    if not a.resume and any(a.out.iterdir()):
        raise ValueError('Choose a fresh run directory or resume')
    torch.manual_seed(cfg['seed'])
    model=UNet(dim,cfg['base'],out_ch=4).to(a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=4)
    from .dual import FourLoss
    loss_fn=FourLoss()
    tr=Cases(rows,a.task,'train')
    va=Cases(rows,a.task,'val')
    best,stale,start=-1.,0,0
    if a.resume:
        ck=torch.load(a.out/'last.pt',weights_only=True,map_location='cpu')
        if (ck['task'],ck['manifest'],ck['cfg'])!=(a.task,digest,cfg):
            raise ValueError('Resume requires the original task, manifest and configuration')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        best,stale,start=ck['best'],ck['stale'],ck['epoch']
    (a.out/'config.json').write_text(json.dumps(dict(cfg=cfg,task=a.task,manifest=digest,
        device=a.device,torch=str(torch.__version__),numpy=np.__version__),indent=2))
    for epoch in range(start+1,cfg['epochs']+1):
        if stale>=cfg['patience']:
            break
        seed=cfg['seed']+epoch
        random.seed(seed)
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        order=rng.permutation(len(tr))
        model.train()
        losses=[]
        bs=cfg['batch_size']
        for j in range(0,len(order),bs):
            batch=[]
            for idx in order[j:j+bs]:
                x,y,key,sp=tr[idx]
                x,y=_foreground_crop(x,y,cfg['patch'],rng)
                x,y=_augment_sample(x,y,rng)
                batch.append((x,y,key,sp))
            x,y,_,_=_pad_collate(batch)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x.to(a.device)),y[:,0].to(a.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        model.eval()
        scores={}
        for r in va.rows:
            x,y,sp=load(r,a.task)
            pred=predict(model,x,cfg['patch'],a.device).argmax(0)
            d=np.mean([binary_metrics(pred==k,y==k,sp,valid=y>=0)['dice'] for k in (1,2,3)])
            scores.setdefault(r['subject_id'].casefold(),[]).append(d)
        score=float(np.mean([np.mean(v) for v in scores.values()]))
        scheduler.step(score)
        improved=score>best
        best=max(score,best)
        stale=0 if improved else stale+1
        record=dict(epoch=epoch,loss=float(np.mean(losses)),val_subject_dice=score,
                    best=best,stale=stale,lr_next=opt.param_groups[0]['lr'])
        print(record,flush=True)
        state=dict(**record,task=a.task,model=model.state_dict(),manifest=digest,cfg=cfg)
        if improved:
            save(state,a.out/'best.pt')
        save(dict(**state,optimizer=opt.state_dict(),scheduler=scheduler.state_dict()),a.out/'last.pt')
        with (a.out/'epochs.jsonl').open('a') as f:
            print(json.dumps(record),file=f)


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows,out,seed):
    measures=['dice','iou','assd','hd95','surface_dice','seconds','selected_fraction']
    groups={}
    for r in rows:
        groups.setdefault((r['unit'],r['subject_id'],r['method']),[]).append(r)
    subjects=[]
    for (unit,s,m),group in groups.items():
        # Propagate undefined distances instead of silently dropping failed scans.
        subjects.append(dict(unit=unit,subject_id=s,method=m,scans=len(group),
                             **{k:np.mean([r[k] for r in group]) for k in measures}))
    write_csv(out/'subjects.csv',subjects)
    rng=np.random.default_rng(seed)
    summary=[]
    for unit in sorted({r['unit'] for r in subjects}):
        for metric in measures:
            def values(m):
                return {r['subject_id']:r[metric] for r in subjects if r['unit']==unit and r['method']==m}
            base=values('A')
            for m in 'ABCD':
                vals=values(m)
                if vals.keys()!=base.keys():
                    raise ValueError('Unpaired arms')
                finite=[v for v in vals.values() if np.isfinite(v)]
                delta=np.array([vals[s]-base[s] for s in base if np.isfinite(vals[s]+base[s])])
                lo=hi=np.nan
                if len(delta)>1:
                    boot=[rng.choice(delta,(100,len(delta))).mean(1) for _ in range(20)]
                    lo,hi=np.percentile(np.concatenate(boot),[2.5,97.5])
                summary.append(dict(unit=unit,metric=metric,method=m,n_total=len(vals),n_defined=len(finite),
                    mean=np.mean(finite) if finite else np.nan,n_paired=len(delta),
                    delta_vs_A=delta.mean() if len(delta) else np.nan,low95=lo,high95=hi))
    write_csv(out/'summary.csv',summary)


def compare(a):
    rows,digest=setup(a)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if ck['task']!=a.task or ck['manifest']!=digest:
        raise ValueError('Wrong task or changed split')
    if any(a.out.iterdir()):
        raise ValueError('Use a fresh comparison directory')
    cfg=ck['cfg']
    model=UNet(len(cfg['patch']),cfg['base'],out_ch=4).to(a.device)
    model.load_state_dict(ck['model'])
    model.eval()
    results=[]
    for r in Cases(rows,a.task,'test').rows:
        x,y,sp=load(r,a.task)
        grid=sp or (1.,)*x.ndim
        def infer(z):
            return predict(model,z,cfg['patch'],a.device)
        infer(x)  # untimed warm-up
        order=list('ABCD')
        random.Random(str(cfg['seed'])+r['case_id']).shuffle(order)
        for m in order:
            def first(z):
                p=infer(z)
                return smooth(p,grid) if m in 'BD' else p
            start=time.perf_counter()
            p=first(x)
            stats={'selected_fraction':0.}
            if m in 'CD':
                p,stats,panels=apply(x,p,grid,first)
            mask=p.argmax(0)
            seconds=time.perf_counter()-start
            if m in 'CD':
                names=['Original','Initial','Entropy','Selected','Enhanced','Second pass','Final']
                z=save_panels(a.out/'panels'/(r['case_id']+'_'+m+'.png'),{name: (np.array([[0,0,0],[1,.6,.1],[.24,.55,1],[0,.85,.55]])[v] if name in ("Initial","Second pass","Final") else v) for name,v in zip(names,panels)},
                              panels[3] if panels[3].any() else panels[1])
                stats['axis2_index']=z
            for k,region in enumerate(('upper','lumen','lower'),1):
                metrics=binary_metrics(mask==k,y==k,sp,cfg['tolerance'],y>=0)
                results.append(dict(region=region,task=a.task,subject_id=r['subject_id'].casefold(),case_id=r['case_id'],
                                expert=r['expert'],method=m,seconds=seconds,**metrics,**stats))
    write_csv(a.out/'per_case_metrics.csv',results)
    for region in ('upper','lumen','lower'):
        folder=a.out/region
        folder.mkdir()
        summarize([r for r in results if r['region']==region],folder,cfg['seed'])
    (a.out/'run.json').write_text(json.dumps(dict(task=a.task,manifest=digest,
        checkpoint=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),epoch=ck['epoch'],
        config=cfg,device=a.device),indent=2))


