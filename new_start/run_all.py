"""Run the two apparatus workflows in separate processes to isolate shared module names."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    subprocess.run([sys.executable, str(ROOT / "simple duct/run_all.py")], check=True)
    subprocess.run([sys.executable, str(ROOT / "high realism/run_all.py")], check=True)
