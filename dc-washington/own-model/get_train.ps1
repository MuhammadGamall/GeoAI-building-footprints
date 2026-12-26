param([int]$part = 0)
$ProgressPreference = 'SilentlyContinue'
$B = 'D:\geoai\bank'
foreach ($s in 'train', 'val') { New-Item -ItemType Directory -Force "$B\dc_train\$s" | Out-Null }
$count = @{ train = 0; val = 0 }
$max = @{ train = 300; val = 40 }
foreach ($row in Import-Csv "$B\train_list.csv" | Where-Object { $script:n++; ($script:n % 4) -eq $part }) {
  $s = $row.split
  if ($count.train -ge $max.train -and $count.val -ge $max.val) { break }
  if ($count[$s] -ge $max[$s]) { continue }
  $img = "$B\dc_train\$s\$($row.id).jpg"
  $lab = "$B\dc_train\$s\$($row.id).geojson"
  if ((Test-Path $img) -and (Test-Path $lab)) { $count[$s]++; continue }
  $env = "$($row.x0),$($row.y0),$($row.x1),$($row.y1)"
  try {
    $q = "https://maps2.dcgis.dc.gov/dcgis/rest/services/DCGIS_DATA/Planimetrics_2023/MapServer/1/query?geometry=$env&geometryType=esriGeometryEnvelope&inSR=26985&outSR=26985&spatialRel=esriSpatialRelIntersects&outFields=OBJECTID&f=geojson"
    Invoke-WebRequest $q -OutFile $lab -UseBasicParsing -TimeoutSec 200
    if (((Get-Content $lab -Raw | ConvertFrom-Json).features).Count -lt 3) { Remove-Item $lab; continue }
    $u = "https://imagery.dcgis.dc.gov/dcgis/rest/services/Ortho/Ortho_2023/ImageServer/exportImage?bbox=$env&bboxSR=26985&imageSR=26985&size=1024,1024&format=jpg&compressionQuality=92&f=image"
    Invoke-WebRequest $u -OutFile "$img.part" -UseBasicParsing -TimeoutSec 300
    if ((Get-Item "$img.part").Length -lt 5000) { Remove-Item "$img.part"; continue }
    Move-Item "$img.part" $img -Force
    $count[$s]++
    if (($count.train + $count.val) % 25 -eq 0) { "train $($count.train) val $($count.val)" }
  } catch { "fail $($row.id) $($_.Exception.Message)"; Start-Sleep 5 }
}
"DONE train $($count.train) val $($count.val)"

