"""One-command tuning replay after installing requirements."""
import os,sys,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
steps=['get_model.py','fit.py','tests.py','evaluate.py']
if not (root/'data/development.parquet').exists():steps.insert(0,'data_build.py')
for script in steps:subprocess.run([sys.executable,script],cwd=root,env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'),check=True)
