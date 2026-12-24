import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.special import xlogy


def entropy(p):
    if len(p)<2 or not np.isfinite(p).all() or p.min()<0 or not np.allclose(p.sum(0),1,atol=1e-5):
        raise ValueError('Invalid probabilities')
    return np.clip(-xlogy(p,p).sum(0)/np.log(len(p)),0,1)


def smooth(p,sp):
    sigma=min(sp)/np.asarray(sp)
    return gaussian_filter(p,(0,*sigma),mode='reflect')


def dynamic_cgbpe(image,p,sp):
    x=np.asarray(image,np.float32)
    h=entropy(p)
    if x.shape!=h.shape or not np.isfinite(x).all():
        raise ValueError('Invalid grid')
    spacing=np.asarray(sp,float)
    if spacing.shape!=(x.ndim,) or min(spacing)<=0 or not np.isfinite(spacing).all():
        raise ValueError('Invalid spacing')
    seg=p.argmax(0)
    edge=np.zeros_like(x,bool)
    pairs=[]
    for i,s in enumerate(spacing):
        l=[slice(None)]*x.ndim
        l[i]=slice(None,-1)
        r=l.copy()
        r[i]=slice(1,None)
        a,b=tuple(l),tuple(r)
        changed=seg[a]!=seg[b]
        edge[a]|=changed
        edge[b]|=changed
        pairs.append((a,b,(min(spacing)/s)**2))
    u=x.copy()
    empty=np.zeros_like(edge)
    stats=dict(selected_fraction=0.,iterations=0,strength=0.,conductance=0.,
               threshold=None,noise_mad=0.,radius=0.,dt=0.)
    if not edge.any():
        return u,empty,stats
    radius=min(spacing)*(1+2*h[edge].mean())
    band=distance_transform_edt(~edge,sampling=spacing)<=radius
    threshold=float(np.quantile(h[band],1-.5*h[band].mean()))
    region=band & (h>=threshold) & (h>0)
    stats.update(radius=float(radius),threshold=threshold)
    if not region.any():
        return u,empty,stats
    residual=(x-gaussian_filter(x,min(spacing)/spacing))[band]
    noise=1.4826*np.median(abs(residual-np.median(residual)))
    differences=np.concatenate([abs(x[b]-x[a])[band[a]&band[b]]*np.sqrt(w) for a,b,w in pairs])
    g=float(np.quantile(differences,.75))
    strength=float(h[region].mean()*noise/(noise+g+1e-8))
    k=float(np.hypot(noise,g))
    stats.update(noise_mad=float(noise),conductance=k,strength=strength)
    if strength<=1e-8 or k<=1e-8:
        return u,empty,stats
    steps=int(np.ceil(12*strength))
    dt=0.9*12*strength/(steps*2*sum(w for _,_,w in pairs))
    for _ in range(steps):
        div=np.zeros_like(x)
        for a,b,w in pairs:
            d=u[b]-u[a]
            flux=w*d*np.exp(-w*(d/k)**2)
            div[a]+=flux
            div[b]-=flux
        u[region]+=dt*div[region]
    stats.update(selected_fraction=float(region.mean()),iterations=steps,dt=float(dt))
    return u,region,stats


def apply(x,p,sp,predict):
    u,region,stats=dynamic_cgbpe(x,p,sp)
    second=predict(u) if region.any() else p
    out=p.copy()
    out[:,region]=second[:,region]
    return out,stats,(x,p.argmax(0),entropy(p),region,u,second.argmax(0),out.argmax(0))

