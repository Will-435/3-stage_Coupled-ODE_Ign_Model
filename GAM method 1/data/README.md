# data

All data for both pipelines (`mhsit_gamm/` and `models/`). `input/` holds what the models are fitted on, including how it was prepared. `output/` holds everything a model run writes. Each is split into `numerical/` (CSV, JSON, text, logs) and `visual/` (PNG, JPG, SVG). The group's references, minutes and notes (`Work data and outlines /`) are kept out of the repository.

`input/numerical/appendixA_clean.csv` was transcribed from Appendix A (PDF pages 143 to 195) of Johnson, Roth and Moussa, *Hot Surface Ignition Tests of Aircraft Fluids* (AFWAL-TR-88-2101, 1988), from the PDF text layer (1,073 rows) or the scanned page images (788 rows), and the curves in `input/numerical/rr_video_curves/` were digitised from the three figures in Rolls-Royce's project introduction video (`input/visual/rr_video_curves/`).

| Folder | Contents | Written by | Read by |
| --- | --- | --- | --- |
| `input/numerical/appendixA_clean.csv` | Every Appendix A injection: 1,861 rows, 331 runs, 52 test days. One row is one injection, ignited 1 or 0 | the transcription above | `mhsit_gamm` on real data: `input_csv: ../data/input/numerical/appendixA_clean.csv` |
| `input/numerical/synthetic/` | Synthetic injections with the same columns, and the truth they were drawn from | `mhsit.synth` | `mhsit_gamm` (default) |
| `input/numerical/rr_video_curves/` | Eight kerosene threshold curves, 740 points: surface temperature (C), air velocity (ft/s). Boundary points, not trials | digitised by the group | comparison with the models (not yet read by code) |
| `input/numerical/models_transcription/` | A second, separate transcription of Appendix A (`insanedoc_input.csv`, 1,859 rows), its `cleaned/` per-fluid files and excluded rows, and the OCR working files in `extraction/` | `models/extraction/`, `models/clean_data.py` | `models/` |
| `input/visual/` | The three source figures of the video curves, and page renders from the `models/` extraction | | reference |
| `output/numerical/mhsit_gamm/` | `per_run/`, `per_day/` and `model/` (comparison, thresholds, recovery, summaries) | `mhsit.run_all` | |
| `output/numerical/mhsit_gamm_threshold/` | The same for the threshold-scale variant, plus `recovery_comparison.csv` and run `logs/` | `mhsit.run_all` with `threshold_variant/config.yaml` | |
| `output/numerical/models/` | Metrics, predictions, curves and thresholds for the logistic, GAM and Bayesian models, and their comparison | `models/` scripts | `models/compare_models.py` |
| `output/visual/mhsit_gamm/`, `output/visual/mhsit_gamm_threshold/` | Figures 1 to 12, PNG and SVG | `mhsit.run_all` | |
| `output/visual/models/` | Probability curves, validation and comparison plots | `models/` scripts | |

The fit caches (`output/numerical/*/model/cache/`, about 200 MB each) are not in git. A full run rebuilds them.
