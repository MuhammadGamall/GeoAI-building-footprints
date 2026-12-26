"""Cross-city test, step 2 (ArcGIS python): Esri USA model, then the same regularization for both sets."""
import json, arcpy
X = r"D:\geoai\bank\cross"
arcpy.env.overwriteOutput = True
arcpy.CheckOutExtension("ImageAnalyst"); arcpy.CheckOutExtension("3D")
arcpy.env.processorType = "GPU"
arcpy.env.cellSize = 0.15
sr = arcpy.SpatialReference(2193)
gdb = X + r"\cross.gdb"
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(X, "cross.gdb")

arcpy.ia.DetectObjectsUsingDeepLearning(X + r"\chch.tif", gdb + r"\esri_raw", r"D:\geoai\esri\models\BuildingFootprint_USA.dlpk",
                                        "padding 128;batch_size 4;threshold 0.5", "NMS", "Confidence", "Class", 0.1,
                                        "PROCESS_AS_MOSAICKED_IMAGE")
print("esri detections", arcpy.management.GetCount(gdb + r"\esri_raw")[0], flush=True)

own = arcpy.management.CreateFeatureclass(gdb, "own_raw", "POLYGON", spatial_reference=sr)
with arcpy.da.InsertCursor(own, ["SHAPE@"]) as c:
    for f in json.load(open(X + r"\own.geojson"))["features"]:
        rings = arcpy.Array([arcpy.Array([arcpy.Point(*p[:2]) for p in r]) for r in f["geometry"]["coordinates"]])
        c.insertRow([arcpy.Polygon(rings, sr)])

for name in ("own", "esri"):
    arcpy.ddd.RegularizeBuildingFootprint(gdb + "\\" + name + "_raw", gdb + "\\" + name + "_reg", "RIGHT_ANGLES_AND_DIAGONALS", 0.8)
    feats = []
    with arcpy.da.SearchCursor(gdb + "\\" + name + "_reg", ["SHAPE@"]) as c:
        for (s,) in c:
            if s:
                feats.append({"type": "Feature", "properties": {}, "geometry": s.__geo_interface__})
    json.dump({"type": "FeatureCollection", "features": feats}, open(X + "\\" + name + "_reg.geojson", "w"))
    print(name, "regularized", len(feats))
print("DONE")
