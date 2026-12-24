"""Inventory a candidate release without extracting it or inferring its labels."""
import argparse,csv,zipfile,re
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('source',type=Path)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
def entries():
    if a.source.is_dir():
        for f in sorted(a.source.rglob('*')):
            if f.is_file():
                yield f.relative_to(a.source).as_posix(),f.stat().st_size
    else:
        with zipfile.ZipFile(a.source) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    yield info.filename,info.file_size

with a.out.open('x',newline='',encoding='utf8') as handle:
    writer=csv.writer(handle)
    writer.writerow(['path','bytes','path_hints_only'])
    for name,size in entries():
        hints=re.findall(r'manual|computerized|automated|network_results|ground_truth_data|MRI|ultrasound|carotid|readme|[-_]LI\.|[-_]MA\.',name,re.I)
        writer.writerow([name,size,';'.join(hints)])
