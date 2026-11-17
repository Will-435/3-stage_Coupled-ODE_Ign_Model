"""Run both fuels' configuration plots and pooled matrices from any directory."""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent


def main():
    scripts = ROOT / "data" / "plot_corr_cov_files"
    runpy.run_path(str(ROOT / "reconstruct_nominals.py"), run_name="__main__")
    runpy.run_path(str(scripts / "fuel_5606/duct_type_bare.py"), run_name="__main__")
    runpy.run_path(str(scripts / "fuel_5606/duct_type_w_clamp.py"), run_name="__main__")
    runpy.run_path(str(scripts / "fuel_5606/duct_type_w_clamp_v.py"), run_name="__main__")
    runpy.run_path(str(scripts / "fuel_5606/corr_cov.py"), run_name="__main__")
    runpy.run_path(str(scripts / "fuel_JP-4/duct_type_bare.py"), run_name="__main__")
    runpy.run_path(str(scripts / "fuel_JP-4/duct_type_w_clamp.py"), run_name="__main__")
    runpy.run_path(str(scripts / "fuel_JP-4/duct_type_w_clamp_v.py"), run_name="__main__")
    runpy.run_path(str(scripts / "fuel_JP-4/corr_cov.py"), run_name="__main__")


if __name__ == "__main__":
    main()
