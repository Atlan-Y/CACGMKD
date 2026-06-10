#!/usr/bin/env python
"""Pack My/ folder for Kaggle upload."""
import os, zipfile, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MY = ROOT / 'My'
OUTPUT = ROOT / 'kaggle_upload.zip'

# Files/dirs to include
INCLUDE = [
    'My/__init__.py',
    'My/train_distill.py',
    'My/evaluate_distill.py',
    'My/run_experiments.py',
    'My/teacher/',
    'My/student/',
    'My/losses/',
    'My/beta/',
    'My/dataset/',
    'My/shapley/',
    'My/saved/',           # Shapley weights + beta
    'My/checkpoints/',      # Teacher models
    'My/kaggle/',            # Kaggle runner
    'RepDistiller/models/', # Teacher architectures
]

with zipfile.ZipFile(OUTPUT, 'w', zipfile.ZIP_DEFLATED) as zf:
    for pattern in INCLUDE:
        p = ROOT / pattern
        if p.is_dir():
            for f in p.rglob('*'):
                if f.is_file() and '__pycache__' not in str(f):
                    zf.write(f, f.relative_to(ROOT))
        elif p.is_file():
            zf.write(p, p.relative_to(ROOT))
        elif '*' in pattern:
            for f in ROOT.glob(pattern):
                if f.is_file():
                    zf.write(f, f.relative_to(ROOT))

size_mb = os.path.getsize(OUTPUT) / (1024*1024)
print(f'Created: {OUTPUT} ({size_mb:.1f} MB)')
