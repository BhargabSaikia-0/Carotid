"""Native-resolution four-trace editor. Saves drafts only."""
import csv,argparse
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image,ImageTk
from src.original import load
from src.dual import target

p=argparse.ArgumentParser()
p.add_argument('case')
p.add_argument('--manifest',type=Path,default=Path('../data/cubs_split.csv'))
p.add_argument('--proposal',action='store_true')
a=p.parse_args()
with a.manifest.open(encoding='utf-8-sig') as f:
    row=next(r for r in csv.DictReader(f) if r['case_id']==a.case)
if a.proposal and row['split']!='train':raise ValueError('Only training proposals allowed')
for k in ('image','li_contour','ma_contour'):
    row[k]=str((a.manifest.parent/row[k]).resolve())
x,_,_=load(row,'cubs')
traces=[{} for _ in range(4)]
if a.proposal:
    data=np.loadtxt(next(folder/(a.case+'.csv') for folder in (Path('../runs/dual_previews'),Path('proposals')) if (folder/(a.case+'.csv')).exists()),delimiter=',',skiprows=1)
    for j in range(4):traces[j]=dict(zip(data[:,0],data[:,j+1]))
win=tk.Tk()
win.title('Draft only | '+a.case+' | '+row['split'])
active=tk.IntVar(value=0)
bar=tk.Frame(win)
bar.pack()
colors=['#ffae38','#ffff58','#58d6ff','#43ef88']
for j,name in enumerate(['Upper outer','Upper inner','Lower inner','Lower outer']):
    tk.Radiobutton(bar,text=name,variable=active,value=j).pack(side='left')
tk.Label(win,text='Click to add points. Drag to trace. Right click to remove nearest x. Clear before redrawing a suggested line.').pack()
img=ImageTk.PhotoImage(Image.fromarray((x*255).astype('uint8')))
canvas=tk.Canvas(win,width=x.shape[1],height=x.shape[0],highlightthickness=0)
canvas.pack()
canvas.create_image(0,0,image=img,anchor='nw')
def redraw():
    canvas.delete('trace')
    for t,c in zip(traces,colors):
        points=sorted(t.items())
        if len(points)>1:canvas.create_line(*[v for pair in points for v in pair],fill=c,tags='trace')
        elif points:
            u,v=points[0]
            canvas.create_oval(u-2,v-2,u+2,v+2,fill=c,tags='trace')
def edit(e):
    t=traces[active.get()]
    if e.num==3:
        if t:del t[min(t,key=lambda k:abs(e.x-k))]
    elif 0<=e.x<x.shape[1] and 0<=e.y<x.shape[0]:t[e.x]=e.y
    redraw()
def clear():
    traces[active.get()].clear()
    redraw()
def save():
    try:
        if min(map(len,traces))<2:raise ValueError('Trace all four lines.')
        col=np.arange(max(min(t) for t in traces),min(max(t) for t in traces)+1)
        if len(col)<2:raise ValueError('No shared span')
        arr=np.column_stack([col]+[np.interp(col,*zip(*sorted(t.items()))) for t in traces])
        folder=Path('drafts')
        folder.mkdir(exist_ok=True)
        path=folder/(a.case+('_corrected' if a.proposal else '_independent')+'.csv')
        tmp=path.with_suffix('.pending')
        np.savetxt(tmp,arr,delimiter=',',header='x,upper_outer,upper_inner,lower_inner,lower_outer',comments='',fmt='%.6f')
        target(tmp,x.shape)
        if path.exists() and not messagebox.askyesno('Draft','Replace this draft?'):return
        tmp.replace(path)
        messagebox.showinfo('Draft saved',str(path)+' requires expert review')
    except Exception as exc:messagebox.showerror('Check traces',str(exc))
for event in ['<Button-1>','<B1-Motion>','<Button-3>']:canvas.bind(event,edit)
tk.Button(bar,text='Clear line',command=clear).pack(side='left')
tk.Button(bar,text='Save draft',command=save).pack(side='left')
redraw()
win.mainloop()
