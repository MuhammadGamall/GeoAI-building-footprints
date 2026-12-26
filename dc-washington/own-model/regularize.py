"""Square up the own-model footprints with ArcGIS Regularize Building Footprint (run with ArcGIS python)."""
import json, arcpy
OUT = r"D:\geoai\bank\model"
arcpy.env.overwriteOutput = True
sr = arcpy.SpatialReference(26985)
gdb = OUT + r"\own.gdb"
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(OUT, "own.gdb")
raw = arcpy.management.CreateFeatureclass(gdb, "raw", "POLYGON", spatial_reference=sr)
with arcpy.da.InsertCursor(raw, ["SHAPE@"]) as c:
    for f in json.load(open(OUT + r"\bld_own.geojson"))["features"]:
        rings = arcpy.Array([arcpy.Array([arcpy.Point(*p[:2]) for p in r]) for r in f["geometry"]["coordinates"]])
        c.insertRow([arcpy.Polygon(rings, sr)])
arcpy.CheckOutExtension("3D")
arcpy.ddd.RegularizeBuildingFootprint(raw, gdb + r"\reg", "RIGHT_ANGLES_AND_DIAGONALS", 0.8)
feats = []
with arcpy.da.SearchCursor(gdb + r"\reg", ["SHAPE@"]) as c:
    for (s,) in c:
        if s:
            feats.append({"type": "Feature", "properties": {}, "geometry": s.__geo_interface__})
json.dump({"type": "FeatureCollection", "features": feats}, open(OUT + r"\bld_own_reg.geojson", "w"))
print("regularized", len(feats))

