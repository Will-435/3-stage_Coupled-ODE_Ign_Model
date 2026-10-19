# Input data

The data files the code reads. Everything else from the group's working folder (`Work data and outlines /`: references, minutes, research notes) is kept out of the repository.

`appendixA_clean.csv` was transcribed from Appendix A (PDF pages 143 to 195) of Johnson, Roth and Moussa, *Hot Surface Ignition Tests of Aircraft Fluids* (AFWAL-TR-88-2101, 1988), from the PDF text layer (1,073 rows) or the scanned page images (788 rows), and the curves in `Data from RR Video Slides/` were digitised from the three figures in Rolls-Royce's project introduction video.

| File | What it is | Used by |
| --- | --- | --- |
| `appendixA_clean.csv` | Every injection in INSANEDOC (Johnson, Roth and Moussa, AFWAL-TR-88-2101, 1988) Appendix A: 1,861 rows, 331 runs, 52 test days. One row is one injection, ignited 1 or 0. | `mhsit_gamm` on real data: set `input_csv: "../Input data/appendixA_clean.csv"` in `mhsit_gamm/config.yaml` |
| `Data from RR Video Slides/*.txt` | Eight kerosene threshold curves digitised from the Rolls-Royce introduction video, 740 points. Columns: surface temperature (C), air velocity (ft/s). Boundary points, not trials. | Comparison with the model thresholds (not yet read by any code) |
| `Data from RR Video Slides/*.png` | The three source figures the curves were traced from | Reference |

The `models/` package has its own separate transcription of Appendix A in `models/data/insanedoc_input.csv`.
