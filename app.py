"""Loopback-only research runner. No patient uploads or proxy predictions."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json, subprocess,sys,threading,secrets
from urllib.parse import urlsplit,parse_qs

ROOT=Path(__file__).resolve().parent
TOKEN=secrets.token_hex(16)
lock=threading.Lock()
job=None
log=[]


def command(task,step):
    if task=='dual':
        args=['--manifest','dual.csv','--task','cubs']
        run='../runs/dual'
        choices={'preview':['propose.py','--limit','10','--out','../runs/dual_previews'],
                 'all':['propose.py','--limit','0','--out','../runs/dual_previews'],
                 'prepare':['prepare.py'],
                 'train':['train.py',*args,'--out',run],
                 'resume':['train.py',*args,'--out',run,'--resume'],
                 'compare':['compare.py',*args,'--checkpoint',run+'/best.pt','--out',run+'_comparison']}
        return [sys.executable,'-u',*choices[step]]
    if task not in ('cubs','segthy'):
        raise ValueError(task)
    raw=f'data/{task}_manifest.csv'
    split=f'data/{task}_split.csv'
    run=f'runs/{task}'
    args=['--task',task,'--manifest',split]
    commands={'split':['scripts/make_splits.py','--manifest',raw,'--out',split],
              'inspect':['scripts/inspect_dataset.py',*args,'--out',run+'_checks'],
              'train':['train.py',*args,'--out',run],
              'resume':['train.py',*args,'--out',run,'--resume'],
              'compare':['compare.py',*args,'--checkpoint',run+'/best.pt','--out',run+'_comparison']}
    return [sys.executable,'-u',*commands[step]]


def blocked(task, step):
    run = ROOT / "runs" / task
    split = ROOT / ("dual_wall/dual.csv" if task=="dual" else f"data/{task}_split.csv")
    if step in ("preview","all","prepare"):
        if not (ROOT/"data/cubs_split.csv").exists():
            return "Create the CUBS split first."
        if step=="prepare" and len((ROOT/"dual_wall/reviews.csv").read_text().strip().splitlines()) < 2:
            return "Add expert reviews to dual_wall/reviews.csv first."
    elif step=="split":
        if split.exists():
            return "Existing split preserved."
        if not (ROOT/f"data/{task}_manifest.csv").exists():
            return f"Missing data/{task}_manifest.csv."
    elif not split.exists():
        return "Prepare reviewed labels first." if task=="dual" else "Create the dataset split first."
    elif step in ("resume","compare"):
        name = "last.pt" if step=="resume" else "best.pt"
        if not (run/name).exists():
            return f"Missing runs/{task}/{name}."
    return ""


def capture(proc):
    for line in proc.stdout:
        log.append(line.rstrip())
        del log[:-120]
    log.append('Exit code '+str(proc.wait()))


def artifacts():
    runs=ROOT/'runs'
    return {str(p.relative_to(ROOT).as_posix()):p for p in runs.rglob('*')
            if p.is_file() and p.suffix in ('.png','.csv','.jsonl') and runs in p.resolve().parents}


class Handler(BaseHTTPRequestHandler):
    def send(self,data,mime='application/json'):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get('Host')!='127.0.0.1:8765':
            return self.send_error(403)
        url=urlsplit(self.path)
        if url.path in ("/cases", "/preview"):
            try:
                import viewer
                cases = viewer.cases()
                if url.path == "/cases":
                    return self.send(json.dumps(list(cases)).encode())
                params = parse_qs(url.query)
                row = cases[params["case"][0]]
                seed = int(params["seed"][0]) if "seed" in params else None
                result = viewer.preview(row, seed)
            except (ImportError, KeyError, OSError, ValueError) as exc:
                result = {"error": str(exc)}
            return self.send(json.dumps(result).encode())
        if url.path=='/status':
            task=parse_qs(url.query).get("task",["dual"])[0]
            if task not in ("dual","cubs","segthy"):
                return self.send_error(400)
            steps=("preview","all","prepare") if task=="dual" else ("split","inspect")
            reasons={step:blocked(task,step) for step in (*steps,"train","resume","compare")}
            return self.send(json.dumps(dict(reasons=reasons,log=log,files=sorted(artifacts()),token=TOKEN,
                    busy=job is not None and job.poll() is None)).encode())
        if url.path=='/result':
            path=artifacts().get(parse_qs(url.query).get('file',[''])[0])
            if path:
                return self.send(path.read_bytes(),'image/png' if path.suffix=='.png' else 'text/plain')
        for key,name,mime in [('/viewer.js','viewer.js','text/javascript'),('/','index.html','text/html'),('/app.js','app.js','text/javascript'),
                               ('/styles.css','styles.css','text/css')]:
            if url.path==key:
                return self.send((ROOT/'ui'/name).read_bytes(),mime)
        self.send_error(404)

    def do_POST(self):
        global job
        if self.headers.get('X-Run')!=TOKEN or self.headers.get('Origin')!='http://127.0.0.1:8765':
            return self.send_error(403)
        with lock:
            if job and job.poll() is None:
                return self.send_error(409)
            try:
                _,task,step=self.path.split('/')
                cmd=command(task,step)
            except (KeyError,ValueError):
                return self.send_error(400)
            if reason := blocked(task,step):
                log[:]=[reason]
                return self.send(b'{}')
            log[:]=[' '.join(cmd[2:])]
            job=subprocess.Popen(cmd,cwd=(ROOT/'dual_wall' if task=='dual' else ROOT),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,errors='replace')
            threading.Thread(target=capture,args=(job,),daemon=True).start()
        self.send(b'{}')


if __name__=='__main__':
    server = ThreadingHTTPServer(('127.0.0.1',8765),Handler)
    print('Open http://127.0.0.1:8765')
    if '--open' in sys.argv:
        import webbrowser
        webbrowser.open('http://127.0.0.1:8765')
    server.serve_forever()
