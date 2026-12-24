from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def save_panels(path, panels, focus):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    z=int(np.argmax(focus.sum((0,1)))) if focus.ndim==3 and focus.any() else focus.shape[-1]//2
    w,h=focus.shape[1],focus.shape[0]
    width=max(155,w)
    canvas=Image.new('RGB',(4*width,((len(panels)+3)//4)*(h+26)),'#102031')
    draw=ImageDraw.Draw(canvas)
    for i,(name,arr) in enumerate(panels.items()):
        a=arr if focus.ndim==2 else arr[:,:,z]
        im=Image.fromarray((np.clip(a,0,1)*255).astype('uint8'))
        x,y=(i%4)*width,(i//4)*(h+26)
        canvas.paste(im,(x,y+24))
        draw.text((x+3,y+4),name,fill='#99e4dd')
    canvas.save(path)
    return z if focus.ndim==3 else ''

