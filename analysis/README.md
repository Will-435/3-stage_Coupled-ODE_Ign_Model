# Analysis files

Created 16 October 2026. Read `MHSIT_data_and_methods_review.md` for findings and `../PROJECT_CONTEXT.md` for project context.

## Reliable counts and derived coordinates

- `data/source_inventory.csv`: 44 original files; SHA-256 allows exact duplicate identification. Derived analysis files are excluded.
- `data/digitised_curves.csv`: all 740 original coordinates from eight text files. Surface temperature is degrees C; original velocity is ft/s; converted velocity is m/s. Metadata identify the curve family and nominal conditions.
- `data/digitised_curve_statistics.csv`: sample means/standard deviations, ranges, Pearson/Spearman correlations, successive coordinate differences and row-order lag-one correlations. Row-order correlation is not a temporal autocorrelation estimate.

Pressure-family fluid temperature is left missing because its figure gives a 25–35 C range rather than a per-coordinate measurement. Air-temperature figure nominal pressure is recorded as 100 kPa based on the companion figures; the low-resolution image contains an inconsistent pressure-unit label and should be checked against its original publication before modelling. Nominal settings are design labels, not independently measured random variables for every traced coordinate.

## Provisional trial extraction

- `data/appendix_trials_text_parsed_provisional.csv`: 1,208 strict text-parsed rows. Incomplete and not fully visually checked. All rows retain the PDF page, nearby headings and extraction status. Five implausibly low air-temperature readings are flagged rather than silently corrected. Eleven fires have no parsable delay.
- `data/appendix_extraction_coverage.csv`: parsed count and available text length per appendix page; zero extracted rows do not imply an empty source page.
- `data/provisional_trial_feature_summary.csv` and `data/provisional_trial_correlations.csv`: exploratory summaries of the 1,203 rows with air temperature at least 60 F. This is a QA screen, not evidence that the other five are genuine low-temperature conditions. Remaining transcription errors and selection bias can affect these summaries.
- `ocr/page-*.json`, `ocr/bands/page-*.json`: independent OCR passes of Appendix A, retaining bounding boxes and recognised text. These are extraction aids, not validated data.
- `data/appendix_ocr_row_candidates.csv` and `data/appendix_ocr_counts.csv`: rough OCR alignment diagnostics. Their counts must not be used as experimental sample sizes; some rows are missing or duplicated.

The numerical table is not model-ready until fluid, injection mode/location, flow rate, duration, thermocouple, heating, baffle and test-series metadata are explicitly reconstructed and checked. Repeated values can be genuine repeats: do not delete duplicate numeric rows without checking their experimental identity.

## Source navigation and reproducibility

- `extracted/`: searchable text for every PDF/Word source. Text errors, particularly on scanned appendix pages, must be checked against page images.
- `introduction_contact_sheet.jpg`: an overview of the eight introduction screenshots.
- `profile_data.py`: reproduces the inventory, strict trial extraction, coordinate conversion and exploratory summaries using NumPy, pandas and pdfplumber.
- `count_appendix.py`: creates the provisional OCR alignment diagnostics; not a validated trial counter.
- `ocr/ocr_appendix.swift` and `ocr/ocr_appendix_bands.swift`: macOS Vision/PDFKit extraction helpers. They require macOS and access to its text-recognition services.
- Selected page renders in this folder support checks of test procedures, units and the historical probability table.

No predictive model has been fitted. The requested work is a data assessment and evidence-based comparison of candidate methods; fitting before metadata and transcription QA would overstate the evidence.
