$ProgressPreference = 'SilentlyContinue'
$out = 'D:\geoai\dc'
New-Item -ItemType Directory -Force "$out\tiles" | Out-Null
$xmin = 392050; $ymin = 141900
foreach ($year in 2023, 2025) {
  foreach ($r in 0..3) { foreach ($c in 0..3) {
    $f = "$out\tiles\${year}_${r}_${c}.tif"
    if (Test-Path $f) { continue }
    $x0 = $xmin + $c * 160; $y1 = $ymin + 640 - $r * 160
    $u = "https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_$year/ImageServer/exportImage?bbox=$x0,$($y1-160),$($x0+160),$y1&bboxSR=26985&imageSR=26985&size=2000,2000&format=tiff&f=image"
    foreach ($try in 1..3) {
      try { Invoke-WebRequest $u -OutFile $f -UseBasicParsing -TimeoutSec 300; "$year $r $c ok"; break }
      catch { "$year $r $c try $try $($_.Exception.Message)"; Start-Sleep 10 }
    }
  } }
}
$env = "$xmin,$ymin,$($xmin+640),$($ymin+640)"
foreach ($l in @(@(1,'buildings'), @(10,'roads'), @(12,'pools'), @(11,'sidewalks'))) {
  $offset = 0; $page = 0
  do {
    $u = "https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer/$($l[0])/query?geometry=$env&geometryType=esriGeometryEnvelope&inSR=26985&outSR=26985&spatialRel=esriSpatialRelIntersects&outFields=OBJECTID&f=geojson&resultOffset=$offset&resultRecordCount=1000"
    $f = "$out\ref_$($l[1])_$page.geojson"
    Invoke-WebRequest $u -OutFile $f -UseBasicParsing -TimeoutSec 200
    $n = (Get-Content $f -Raw | ConvertFrom-Json).features.Count
    "$($l[1]) page $page : $n"
    $offset += $n; $page++
  } while ($n -eq 1000)
}
"DONE"
