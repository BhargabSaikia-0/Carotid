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
        if url.path=='/status':
            return self.send(json.dumps(dict(log=log,files=sorted(artifacts()),token=TOKEN,
                    busy=job is not None and job.poll() is None)).encode())
        if url.path=='/result':
            path=artifacts().get(parse_qs(url.query).get('file',[''])[0])
            if path:
                return self.send(path.read_bytes(),'image/png' if path.suffix=='.png' else 'text/plain')
        for key,name,mime in [('/','index.html','text/html'),('/app.js','app.js','text/javascript'),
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
            log[:]=[' '.join(cmd[2:])]
            job=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,errors='replace')
            threading.Thread(target=capture,args=(job,),daemon=True).start()
        self.send(b'{}')


if __name__=='__main__':
    print('Open http://127.0.0.1:8765')
    ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()

