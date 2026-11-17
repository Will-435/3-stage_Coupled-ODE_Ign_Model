This folder holds the original `App_A.xlsx` workbook transcribed from INSANEDOC Appendix A. The filename is App_A, not Ann_A. It is read-only input; scripts never overwrite it.

The `data` sheet contains individual trials. The other sheets describe the columns, source notes and fuel summary. pandas reads and filters the trial sheet in the Python files under `../plot_corr_cov_files/`. The workbook does not contain fluid-temperature measurements, so those graphs are omitted.

