import numpy as np

def trace(score):
    h,w=score.shape
    best=score[:,0].copy()
    back=np.zeros((w,h),int)
    for i in range(1,w):
        pad=np.pad(best,2,constant_values=-np.inf)
        choices=np.stack([pad[k:k+h]-.055*abs(k-2) for k in range(5)])
        back[i]=np.arange(h)+choices.argmax(0)-2
        best=score[:,i]+choices.max(0)
    if not np.isfinite(best.max()):
        raise ValueError('No continuous path')
    path=[best.argmax()]
    for i in range(w-1,0,-1):
        path.append(back[i,path[-1]])
    return np.array(path[::-1])


