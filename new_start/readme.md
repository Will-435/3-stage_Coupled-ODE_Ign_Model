# Ignition modelling: two experimental phases

- **simple duct/**: existing bare/clamp analyses, explicit plotting files, source workbook and outputs.
- **high realism/**: F-16 apparatus analyses for all five fuels, organised by release method and spray direction, including combined-direction figures.

Each phase has its own `requirements.txt`, `run_all.py`, tests, documentation and `data/{input,plot_corr_cov_files,output}` template. JSON lives only in each phase's `data/output/json/`. Workbooks are identical read-only copies of the original complete Appendix A transcription; each workflow selects its own apparatus. Pooled matrices are now phase-specific.

Run a phase from its directory: `python run_all.py`. Or run both from here: `python run_all.py`. Install the phase requirements first. Folder names deliberately contain spaces; quote paths in terminal commands.
