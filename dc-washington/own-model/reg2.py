"""Same regularization as version 1 (run with ArcGIS python)."""
import json, arcpy
M = r"D:\geoai\bank\model2"
arcpy.env.overwriteOutput = True
arcpy.CheckOutExtension("3D")
gdb = M + r"\v2.gdb"
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(M, "v2.gdb")
for name, wkid in (("chch", 2193), ("dc", 26985)):
    sr = arcpy.SpatialReference(wkid)
    raw = arcpy.management.CreateFeatureclass(gdb, name + "_raw", "POLYGON", spatial_reference=sr)
    with arcpy.da.InsertCursor(raw, ["SHAPE@"]) as c:
        for f in json.load(open(M + "\\" + name + ".geojson"))["features"]:
            rings = arcpy.Array([arcpy.Array([arcpy.Point(*p[:2]) for p in r]) for r in f["geometry"]["coordinates"]])
            c.insertRow([arcpy.Polygon(rings, sr)])
    arcpy.ddd.RegularizeBuildingFootprint(raw, gdb + "\\" + name + "_reg", "RIGHT_ANGLES_AND_DIAGONALS", 0.8)
    feats = []
    with arcpy.da.SearchCursor(gdb + "\\" + name + "_reg", ["SHAPE@"]) as c:
        for (s,) in c:
            if s:
                feats.append({"type": "Feature", "properties": {}, "geometry": s.__geo_interface__})
    json.dump({"type": "FeatureCollection", "features": feats}, open(M + "\\" + name + "_reg.geojson", "w"))
    print(name, "regularized", len(feats))
print("DONE")
