# Provisional high-realism nominal grouping

Report targets: velocity 0,1,2,4,6,8,11 ft/s (Table 9); air temperature 120,300,600°F (Table 8); pressure 5,10,14.4,20 psia (Table 7). A unique nearest target must be within 0.5 ft/s, 50°F or 1 psia respectively. These are analyst review limits, not source measurement-error bounds. Settings remain candidates until experimental-series verification.

Measured columns are never overwritten. Nominal columns, offsets, status, assignment basis and source heading/page/row IDs are exported. Conflicting explicit 20-fps headings and temperature sweeps without bleed-air heating are excluded from nominal curves and retained for review. The original `nominal_group_eligible` column remains false for high-realism records; `candidate_group_eligible` explicitly identifies exploratory use, not verified membership.

General injection defaults from Section 2.2.2 (printed p.38) are labelled inferred where unstated: spray 8 ml/s for 5 s; stream 2 ml/s for 10 s. These are stored in separate analysis columns, preserving the workbook's blanks. Missing drip settings remain unknown. No fluid-temperature targets are available. Lines connect lowest measured fire temperature within one context/pressure/temperature/direction at each candidate velocity, without pooling directions or assigning ignition probabilities.
