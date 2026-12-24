import csv
import hashlib
import re
from pathlib import Path
import numpy as np
import torch
from .io import read_array, volume
from .preprocess import normalize_image, wall


def manifest(path, split=True):
    path=Path(path)
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):
            raise ValueError('Missing or duplicated columns')
        rows=[{k:v.strip() for k,v in r.items()} for r in reader]
    if not rows:
        raise ValueError('Empty manifest')
    cases,images,subjects=set(),set(),{}
    for r in rows:
        for key in ('case_id','subject_id','image','expert','release','annotation','modality'):
            if not r.get(key):
                raise ValueError('Missing '+key)
        if r['annotation']!='manual' or r['modality']!='US':
            raise ValueError('Require verified manual ultrasound labels')
        if not re.fullmatch('[a-zA-Z0-9_-]+',r['case_id']):
            raise ValueError('Use simple pseudonymous case IDs')
        for k in ('image','label','li_contour','ma_contour','wall_mask'):
            if r.get(k):
                r[k]=str((path.parent/r[k]).resolve(strict=True))
        case=r['case_id'].casefold()
        with open(r['image'],'rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        r["_image_hash"]=digest
        if case in cases or digest in images:
            raise ValueError('Repeated case or duplicate image bytes')
        cases.add(case)
        images.add(digest)
        if split:
            key=r['subject_id'].casefold()
            if subjects.setdefault(key,r['split'])!=r['split']:
                raise ValueError('Subject leakage')
    if split and set(subjects.values())!={'train','val','test'}:
        raise ValueError('Require disjoint train, val, test')
    if len({r['release'] for r in rows})!=1:
        raise ValueError('Separate releases')
    return rows


def load(r,task):
    if task=='cubs':
        x=read_array(r['image'])
        if x.ndim==3 and x.shape[-1]==3:
            x=x @ [.299,.587,.114]
        if x.ndim!=2:
            raise ValueError('Expected 2D image')
        if r.get('wall_mask'):
            if r.get('li_contour') or r.get('ma_contour'):
                raise ValueError('Ambiguous ground truth')
            y=read_array(r['wall_mask'])
            if not (np.isin(y,[0,1]).all() or np.isin(y,[0,255]).all()):
                raise ValueError('Expected a binary mask')
            y=(y>0).astype(np.int64)
        else:
            if r.get('coordinates')!='xy0_far':
                raise ValueError('Verify zero-based x,y far-wall contours')
            y=wall(read_array(r['li_contour']),read_array(r['ma_contour']),x.shape)
        sp=None
        if r.get('pixel_spacing_mm'):
            sp=tuple(map(float,r['pixel_spacing_mm'].split(';')))
            if len(sp)==1:
                sp=sp*2
            if len(sp)!=2 or not np.isfinite(sp).all() or min(sp)<=0:
                raise ValueError('Invalid row/column calibration')
    elif task=='segthy':
        if r.get('target')!='common_carotid' or 'mri' in Path(r['image']).stem.lower():
            raise ValueError('Verify US common carotid labels')
        x,a,sp=volume(r['image'])
        m,b,_=volume(r['label'])
        ids=set(map(int,r['label_id'].split(';')))
        if not np.allclose(a,b,rtol=0,atol=1e-4) or not np.equal(m,np.round(m)).all():
            raise ValueError('Grid mismatch or nonintegral labels')
        if min(ids)<=0 or not ids.issubset(np.unique(m)):
            raise ValueError('Missing or invalid carotid IDs')
        y=np.isin(m,list(ids)).astype(np.int64)
    else:
        raise ValueError(task)
    if x.shape!=y.shape or not (y==1).any() or not (y==0).any():
        raise ValueError('Check alignment or missing foreground/background')
    return normalize_image(x),y,sp


class Cases(torch.utils.data.Dataset):
    def __init__(self,rows,task,split):
        self.rows=[r for r in rows if r['split']==split]
        self.task=task

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        x,y,sp=load(r,self.task)
        return torch.from_numpy(x[None]),torch.from_numpy(y[None]),r['case_id'],sp


