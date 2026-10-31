"""Run cleaning, the three separate models, then the comparison plots."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    for script in ["clean_data.py", "regularised_logistic.py", "restrained_gam.py",
                   "bayesian_hierarchical.py", "compare_models.py"]:
        print(f"\nRunning {script}", flush=True)
        subprocess.run([sys.executable, str(HERE / script)], check=True)
