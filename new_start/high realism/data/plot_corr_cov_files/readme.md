# Plot source files

Shared helpers prepare pandas groups and metadata only. Fuel directories hold pooled matrices and release-method directories. Direction selections are Python files, not additional code directories. Each output PNG has its own explicit loop-free drawing function at the bottom of its source file. Combined bubble files put both directions in one PNG with separate panels, without pooling their minima. Only temperature-named bubble PNGs are generated; corr_cov.py exports numeric matrices without PNGs. Missing combinations export documentation instead of an invented plot.
