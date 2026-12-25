/* Riyadh GeoAI viewer: MapLibre GL + Chart.js, all data static under ./data */
const D = window.RIYADH_DATA || "data/";   // the hosted copy points this at a CDN mirror of web/data
// No third-party basemap: the Sentinel-2 composites are the basemap.
const BASE = { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#0d1117" } }] };
const YEAR_RAMP = ["#7b2cbf", "#3a86ff", "#06d6a0", "#ffd166", "#ff6b35", "#ef233c", "#ffffff"];
const METRICS = y => ({
  [`built_pct_${y}`]: ["Built-up share %", "#ffe0b2", "#e65100"],
  [`green_pct_${y}`]: ["Greenery share %", "#e8f5e9", "#1b5e20"],
  newdev_ha: ["New development since 2021 (ha)", "#fff3e0", "#d84315"],
  earthworks_ha: ["Earthworks area (ha)", "#fff8e1", "#ff8f00"],
  green_change_ha: ["Greenery change (ha)", "#ffebee", "#2e7d32"],
  buildings_per_km2: ["Buildings per km²", "#e3f2fd", "#0d47a1"],
  building_cover_pct: ["Building footprint cover %", "#ede7f6", "#4527a0"],
  road_km_per_km2: ["Road density (km/km²)", "#eceff1", "#37474f"],
});

let meta, years, idx, districts, metric, compareOn = false;
const maps = [];
const $ = id => document.getElementById(id);
const fmt = (v, d = 0) => Number(v).toLocaleString("en-US", { maximumFractionDigits: d });

async function init() {
  meta = await (await fetch(D + "meta.json")).json();
  districts = await (await fetch(D + "districts.geojson")).json();
  years = meta.years.map(Number);
  idx = years.length - 1;
  const last = years[years.length - 1];
  const M = METRICS(last);
  metric = `built_pct_${last}`;
  $("metric").innerHTML = Object.entries(M).map(([k, v]) => `<option value="${k}">${v[0]}</option>`).join("");
  $("year").max = years.length - 1; $("year").value = idx;
  for (const s of ["yearA", "yearB"]) $(s).innerHTML = years.map(y => `<option>${y}</option>`).join("");
  $("yearA").value = years[0]; $("yearB").value = last;
  $("newdevRamp").innerHTML = newdevYears().map((y, i) => `<i style="background:${YEAR_RAMP[i % YEAR_RAMP.length]}"></i>${y}`).join(" ");
  kpis(); trend(); model();

  maps.push(makeMap("map"), makeMap("mapB"));
  sync(maps[0], maps[1]); sync(maps[1], maps[0]);
  maps[0].on("load", () => { setupLayers(maps[0], years[idx]); bindUI(); });
  maps[1].on("load", () => setupLayers(maps[1], last));
}

function newdevYears() {
  return Object.keys(meta.city.new_development.by_year_ha || {}).map(Number).sort();
}

function makeMap(id) {
  const c = meta.images[years[0]];
  return new maplibregl.Map({ container: id, style: BASE, attributionControl: { compact: true },
    bounds: [c[3], c[1]], fitBoundsOptions: { padding: 20 }, maxZoom: 17, minZoom: 8 });
}

function sync(a, b) {
  a.on("move", () => { if (a._syncing) return; b._syncing = true;
    b.jumpTo({ center: a.getCenter(), zoom: a.getZoom(), bearing: a.getBearing(), pitch: a.getPitch() });
    b._syncing = false; });
}

function setupLayers(map, year) {
  const c = meta.images[year];
  map.addSource("s2", { type: "image", url: `${D}s2_${year}.jpg`, coordinates: c });
  map.addLayer({ id: "imagery", type: "raster", source: "s2", paint: { "raster-fade-duration": 0 } });
  map.addSource("lc", { type: "image", url: `${D}lc_${year}.png`, coordinates: c });
  map.addLayer({ id: "landcover", type: "raster", source: "lc", layout: { visibility: "none" },
    paint: { "raster-opacity": 0.75, "raster-resampling": "nearest", "raster-fade-duration": 0 } });

  map.addSource("districts", { type: "geojson", data: districts, promoteId: "district_id" });
  map.addLayer({ id: "districts", type: "fill", source: "districts",
    layout: { visibility: "none" },
    paint: { "fill-color": colorExpr(), "fill-opacity": ["case", ["boolean", ["feature-state", "hover"], false], 0.55, 0.32] } });
  map.addLayer({ id: "districts-line", type: "line", source: "districts", layout: { visibility: "none" },
    paint: { "line-color": "#ffffff", "line-opacity": 0.35, "line-width": 0.6 } });
  map.addSource("aoi", { type: "geojson", data: D + "aoi.geojson" });
  map.addLayer({ id: "aoi", type: "line", source: "aoi", paint: { "line-color": "#f2b84b", "line-width": 1.6 } });

  const ny = newdevYears();
  const yearColor = ny.length
    ? ["match", ["get", "first_year"], ...ny.flatMap((y, i) => [y, YEAR_RAMP[i % YEAR_RAMP.length]]), "#ffffff"]
    : "#f2b84b";
  map.addSource("newdev", { type: "geojson", data: D + "new_development.geojson" });
  map.addLayer({ id: "newdev", type: "fill", source: "newdev",
    filter: ["<=", ["get", "first_year"], year],
    paint: { "fill-color": yearColor, "fill-opacity": 0.8, "fill-outline-color": "#000" } });
  map.addSource("earthworks", { type: "geojson", data: D + "earthworks.geojson" });
  map.addLayer({ id: "earthworks", type: "line", source: "earthworks", layout: { visibility: "none" },
    filter: ["==", ["get", "year"], year],
    paint: { "line-color": "#ffca28", "line-width": 1.4 } });
  map.addSource("osm", { type: "geojson", data: D + "osm_construction.geojson" });
  map.addLayer({ id: "osm", type: "line", source: "osm", layout: { visibility: "none" },
    paint: { "line-color": "#4fc3f7", "line-width": 1.6, "line-dasharray": [2, 1] } });

  let hover = null;
  map.on("mousemove", "districts", e => {
    if (hover !== null) map.setFeatureState({ source: "districts", id: hover }, { hover: false });
    hover = e.features[0].id; map.setFeatureState({ source: "districts", id: hover }, { hover: true });
    map.getCanvas().style.cursor = "pointer";
  });
  map.on("mouseleave", "districts", () => {
    if (hover !== null) map.setFeatureState({ source: "districts", id: hover }, { hover: false });
    hover = null; map.getCanvas().style.cursor = "";
  });
  map.on("click", "districts", e => districtCard(e.features[0].properties));
  map.on("click", "newdev", e => {
    const p = e.features[0].properties;
    new maplibregl.Popup().setLngLat(e.lngLat)
      .setHTML(`<b>New development</b><br>built from ${p.first_year}<br>${fmt(p.area_ha, 1)} ha`).addTo(map);
  });
}

function colorExpr() {
  const vals = districts.features.map(f => +f.properties[metric]).filter(Number.isFinite).sort((a, b) => a - b);
  const q = p => vals[Math.min(vals.length - 1, Math.floor(p * vals.length))];
  const [, lo, hi] = METRICS(years[years.length - 1])[metric];
  let a = q(0.05), b = q(0.95);
  if (!(b > a)) b = a + 1;
  return ["interpolate", ["linear"], ["to-number", ["get", metric]], a, lo, b, hi];
}

function setYear(map, y) {
  const c = meta.images[y];
  map.getSource("s2").updateImage({ url: `${D}s2_${y}.jpg`, coordinates: c });
  map.getSource("lc").updateImage({ url: `${D}lc_${y}.png`, coordinates: c });
  map.setFilter("newdev", ["<=", ["get", "first_year"], y]);
  map.setFilter("earthworks", ["==", ["get", "year"], y]);
}

function bindUI() {
  $("year").oninput = e => { idx = +e.target.value; $("yearLabel").textContent = years[idx]; setYear(maps[0], years[idx]); };
  $("yearLabel").textContent = years[idx];
  document.querySelectorAll("[data-layer]").forEach(cb => cb.onchange = () => {
    const ids = cb.dataset.layer === "districts" ? ["districts", "districts-line"] : [cb.dataset.layer];
    for (const m of maps) for (const id of ids) if (m.getLayer(id)) m.setLayoutProperty(id, "visibility", cb.checked ? "visible" : "none");
  });
  $("metric").onchange = e => { metric = e.target.value; for (const m of maps) if (m.getLayer("districts")) m.setPaintProperty("districts", "fill-color", colorExpr()); };
  $("compare").onchange = e => toggleCompare(e.target.checked);
  $("yearA").onchange = () => { if (compareOn) setYear(maps[0], +$("yearA").value); updateTags(); };
  $("yearB").onchange = () => { if (compareOn) setYear(maps[1], +$("yearB").value); updateTags(); };
  const sw = $("swipe");
  let drag = false;
  sw.onpointerdown = e => { drag = true; sw.setPointerCapture(e.pointerId); };
  sw.onpointerup = () => { drag = false; };
  sw.onpointermove = e => { if (drag) placeSwipe(e.clientX - $("mapwrap").getBoundingClientRect().left); };
}

function placeSwipe(x) {
  const w = $("mapwrap").clientWidth;
  x = Math.max(0, Math.min(w, x));
  $("swipe").style.left = x + "px";
  $("map").style.clipPath = `inset(0 ${w - x}px 0 0)`;
}

function toggleCompare(on) {
  compareOn = on;
  $("compareRow").classList.toggle("hidden", !on);
  $("mapB").classList.toggle("hidden", !on);
  $("swipe").classList.toggle("hidden", !on);
  $("tags").classList.toggle("hidden", !on);
  $("year").disabled = on;
  $("map").style.zIndex = 2; $("mapB").style.zIndex = 1;
  if (on) {
    maps[1].resize(); maps[1].jumpTo({ center: maps[0].getCenter(), zoom: maps[0].getZoom() });
    setYear(maps[0], +$("yearA").value); setYear(maps[1], +$("yearB").value);
    placeSwipe($("mapwrap").clientWidth / 2);
  } else {
    $("map").style.clipPath = "none"; setYear(maps[0], years[idx]);
  }
  updateTags();
}

function updateTags() { $("tagA").textContent = $("yearA").value; $("tagB").textContent = $("yearB").value; }

function kpis() {
  const c = meta.city, y0 = years[0], y1 = years[years.length - 1];
  const b0 = c.built_ha[y0], b1 = c.built_ha[y1];
  const items = [
    [fmt(b1 / 100, 0) + " km²", `built-up ${y1} (${b1 >= b0 ? "+" : ""}${fmt((b1 - b0) / b0 * 100, 1)}% vs ${y0})`],
    [fmt(c.new_development.area_ha / 100, 1) + " km²", `new development, ${fmt(c.new_development.patches)} patches`],
    [fmt(c.greenery_ha[y1] / 100, 1) + " km²", `greenery ${y1} (${y0}: ${fmt(c.greenery_ha[y0] / 100, 1)})`],
    [fmt(c.vectors.buildings), `buildings in ${c.vectors.districts} districts`],
  ];
  $("kpis").innerHTML = items.map(([b, s]) => `<div class="kpi"><b>${b}</b><span>${s}</span></div>`).join("");
}

function trend() {
  const c = meta.city;
  new Chart($("trend"), {
    type: "line",
    data: { labels: years, datasets: [
      { label: "Built-up km²", data: years.map(y => c.built_ha[y] / 100), borderColor: "#ef5350", backgroundColor: "#ef5350", yAxisID: "y", tension: .3 },
      { label: "Greenery km²", data: years.map(y => c.greenery_ha[y] / 100), borderColor: "#43a047", backgroundColor: "#43a047", yAxisID: "y1", tension: .3 },
    ] },
    options: { plugins: { legend: { labels: { color: "#c9d1d9", boxWidth: 10 } } },
      scales: { x: { ticks: { color: "#8b98a5" }, grid: { color: "#1c2430" } },
        y: { ticks: { color: "#ef9a9a" }, grid: { color: "#1c2430" } },
        y1: { position: "right", ticks: { color: "#a5d6a7" }, grid: { display: false } } } }
  });
}

function model() {
  const m = meta.model, u = m.unet_vs_esri_2023_test_blocks, b = m.baseline_esri2022_as_2023;
  const rows = ["built", "vegetation", "open land"].map(k =>
    `<tr><td>${k}</td><td>${u.iou[k].toFixed(2)}</td><td>${b.iou[k].toFixed(2)}</td></tr>`).join("");
  $("model").innerHTML = `<table><tr><th>IoU, 2023 test blocks</th><th>U-Net</th><th>Esri 2022 as 2023</th></tr>${rows}
    <tr><td>overall accuracy</td><td>${(u.overall_accuracy * 100).toFixed(1)}%</td><td>${(b.overall_accuracy * 100).toFixed(1)}%</td></tr></table>
    <p>Trained on 2019-2021, never saw 2023 or the test blocks. The baseline reuses last year's Esri map: a model that
    only memorised the past would score like it.</p>`;
}

function districtCard(p) {
  const y0 = years[0], y1 = years[years.length - 1];
  const r = (k, v) => `<tr><td>${k}</td><td>${v}</td></tr>`;
  $("districtCard").classList.remove("hidden");
  $("districtCard").innerHTML = `<h3>${p.name_en || "District"}</h3><div class="ar" dir="rtl">${p.name_ar || ""}</div><table>
    ${r("Area", fmt(p.area_km2, 1) + " km²")}
    ${r(`Built-up ${y1}`, fmt(p[`built_pct_${y1}`], 1) + "%")}
    ${r(`Built-up ${y0} → ${y1}`, fmt(p[`built_ha_${y0}`]) + " → " + fmt(p[`built_ha_${y1}`]) + " ha")}
    ${r(`Greenery ${y1}`, fmt(p[`green_ha_${y1}`], 1) + " ha (" + (p.green_change_ha >= 0 ? "+" : "") + fmt(p.green_change_ha, 1) + ")")}
    ${r("New development", fmt(p.newdev_ha, 1) + " ha")}
    ${r("Earthworks", fmt(p.earthworks_ha, 1) + " ha")}
    ${r("Buildings", fmt(p.buildings) + " (" + fmt(p.buildings_per_km2) + "/km²)")}
    ${r("Roads", fmt(p.road_km, 1) + " km")}</table>`;
}

init();
