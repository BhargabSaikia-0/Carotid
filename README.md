# Western | Carotid ultrasound research

Two separate interim experiments. CUBS measures a 2D far-wall strip. SegThy measures a manually delineated 3D carotid structure in ultrasound. No interim wall volumes, pooled scores or claim of Zhou replication.

**Status** — Synthetic CPU runs only. No raw release, trained clinical model or real performance estimate is included. See DATASET_NOTES.md before constructing a manifest, TECHNICAL_REPORT.md for assumptions and audit, TEST_LOG.txt for execution evidence. The original ZIP remains unchanged.

## Windows setup

Open PowerShell in this extracted directory. Use Python 3.12. A GPU is optional. Select a compatible CUDA build of the pinned torch release if needed.

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
~~~

If the Windows python alias is inactive, replace the first command with the following on the original workstation.

~~~powershell
& "$HOME\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
~~~

On Linux use python3.12 -m venv .venv, activate with source .venv/bin/activate, then replace each PowerShell invocation prefix (& $py) below with python. The notebook assumes the extracted project is the working directory.

## Prepare releases

Place extracted, authorized data under data/cubs and data/segthy or point the inventory script at each ZIP. Keep outputs local. Copy templates once, then populate them using release records. This human mapping step is required because the actual annotation files were unavailable. Do not train on unverified templates.

~~~powershell
& $py scripts/inventory.py data/cubs --out data/cubs_inventory.csv
& $py scripts/inventory.py data/segthy --out data/segthy_inventory.csv
Copy-Item data/templates/cubs_manifest_template.csv data/cubs_manifest.csv
Copy-Item data/templates/segthy_manifest_template.csv data/segthy_manifest.csv
~~~

After completing the manifests, run each study separately. The commands below use the shared seed 42. Use an empty new run directory for a new experiment. Retain the same split CSV in place. The comparison checks manifest and source bytes. The manifests contain absolute local paths after splitting.

### CUBS

~~~powershell
& $py scripts/make_splits.py --manifest data/cubs_manifest.csv --out data/cubs_split.csv --seed 42
& $py scripts/inspect_dataset.py --task cubs --manifest data/cubs_split.csv --out runs/cubs_checks
~~~

Check checks.csv, calibration and overlays. Confirm every failure is resolved. Freeze eligibility before examining model errors. Then train.

~~~powershell
& $py train.py --task cubs --manifest data/cubs_split.csv --out runs/cubs --config configs/experiment.yaml
~~~

### SegThy

~~~powershell
& $py scripts/make_splits.py --manifest data/segthy_manifest.csv --out data/segthy_split.csv --seed 42
& $py scripts/inspect_dataset.py --task segthy --manifest data/segthy_split.csv --out runs/segthy_checks
~~~

Check the original multiplanar volumes in a geometry-aware viewer alongside checks.csv and the overlays. Confirm expert provenance, label IDs, side, affine and subject grouping before training.

~~~powershell
& $py train.py --task segthy --manifest data/segthy_split.csv --out runs/segthy --config configs/experiment.yaml
~~~

For an interrupted job, rerun its training command with --resume appended and identical settings. Every epoch produces a JSON log and last.pt. best.pt is selected on mean validation subject Dice. Optional flags include --device cpu, --lr, --epochs, --patience, --seed and --batch-size. Use a separate config and output for a new trial.

## Locked evaluation

After selecting all methods and settings on development data, run once per study. Keep CUBS and SegThy outputs separate.

~~~powershell
& $py compare.py --task cubs --manifest data/cubs_split.csv --checkpoint runs/cubs/best.pt --out runs/cubs_comparison
& $py compare.py --task segthy --manifest data/segthy_split.csv --checkpoint runs/segthy/best.pt --out runs/segthy_comparison
~~~

A = residual U-Net. B = A plus Gaussian probability smoothing. C = A plus selective CGBPE. D = CGBPE using B on both passes. Read per_case_metrics.csv, subjects.csv, summary.csv and run.json. In panels, C starts with A and D starts with B. For 3D the displayed slice index is recorded. A single rendered slice is for review only. The full volume determines the metrics.

## Optional interface

~~~powershell
& $py app.py
~~~

Open http://127.0.0.1:8765 locally. The console runs these same commands with default paths, shows logs and opens saved CSVs and images. It replaces the original upload/proxy demo. Keep the machine private. Closing the browser does not cancel a job. No patient upload, automatic label guesses or Ar-PlaqSegm1 path is included.

## Directory guide

- app.py, ui/ — loopback runner and output viewer
- train.py, compare.py — experiment entry points
- configs/experiment.yaml — defaults and patch sizes
- data/templates/ — CSV schemas
- scripts/ — inventory, make_splits, inspect_dataset
- src/ — io, datasets, preprocess, models, training, engine, refinement, metrics, display, cain
- tests/ — synthetic unit, integration and restart checks
- notebooks/ — staged Colab example
- SOURCE_INVENTORY.tsv, TEST_LOG.txt, DATASET_NOTES.md, TECHNICAL_REPORT.md — audit evidence
- requirements.txt, LICENSE, .gitignore — environment, original license and exclusions

