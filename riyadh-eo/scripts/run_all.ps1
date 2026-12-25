# Full pipeline, end to end. Each step skips work that already exists, so it can be re-run safely.
$ErrorActionPreference = "Stop"
$py = $env:PYTHON; if (-not $py) { $py = "python" }
Set-Location (Join-Path $PSScriptRoot "..\src")
& $py -m riyadh_eo.aoi          # 1. city boundary + districts (OSM)
& $py -m riyadh_eo.s2           # 2. annual Sentinel-2 composites, 2019-2026
& $py -m riyadh_eo.labels       # 3. Esri land cover 2017-2023 on the same grid (weak labels)
& $py -m riyadh_eo.model        # 4. train + test the U-Net (GPU)
& $py -m riyadh_eo.mapping      # 5. land-cover map for every year
& $py -m riyadh_eo.vectors      # 6. Overture buildings/roads, OSM construction sites
& $py -m riyadh_eo.change       # 7. greenery, new development, earthworks
& $py -m riyadh_eo.districts    # 8. per-district indicators
& $py -m riyadh_eo.export_web   # 9. web-ready layers for the viewer
