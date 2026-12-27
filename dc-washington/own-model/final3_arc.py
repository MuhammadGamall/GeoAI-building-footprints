"""ArcGIS python: Esri USA model on Wellington, then the same regularization for every set."""
import json, arcpy
X, M3 = r"D:\geoai\bank\blind", r"D:\geoai\bank\model3"
arcpy.env.overwriteOutput = True
arcpy.CheckOutExtension("ImageAnalyst"); arcpy.CheckOutExtension("3D")
arcpy.env.processorType = "GPU"
arcpy.env.cellSize = 0.15
gdb = X + r"\blind.gdb"
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(X, "blind.gdb")
arcpy.ia.DetectObjectsUsingDeepLearning(X + r"\wlg.tif", gdb + r"\esri_raw", r"D:\geoai\esri\models\BuildingFootprint_USA.dlpk",
                                        "padding 128;batch_size 4;threshold 0.5", "NMS", "Confidence", "Class", 0.1,
                                        "PROCESS_AS_MOSAICKED_IMAGE")
print("esri detections", arcpy.management.GetCount(gdb + r"\esri_raw")[0], flush=True)


def load(name, path, wkid):
    fc = arcpy.management.CreateFeatureclass(gdb, name, "POLYGON", spatial_reference=arcpy.SpatialReference(wkid))
    with arcpy.da.InsertCursor(fc, ["SHAPE@"]) as c:
        for f in json.load(open(path))["features"]:
            rings = arcpy.Array([arcpy.Array([arcpy.Point(*p[:2]) for p in r]) for r in f["geometry"]["coordinates"]])
            c.insertRow([arcpy.Polygon(rings, arcpy.SpatialReference(wkid))])


jobs = [("esri_raw", X + r"\esri_reg.geojson")]
for name, path, wkid, out in (("bunyan", X + r"\bunyan.geojson", 2193, X + r"\bunyan_reg.geojson"),
                              ("v1", X + r"\v1.geojson", 2193, X + r"\v1_reg.geojson"),
                              ("v2", X + r"\v2.geojson", 2193, X + r"\v2_reg.geojson"),
                              ("chch3", M3 + r"\chch.geojson", 2193, M3 + r"\chch_reg.geojson"),
                              ("dc3", M3 + r"\dc.geojson", 26985, M3 + r"\dc_reg.geojson")):
    load(name, path, wkid)
    jobs.append((name, out))
for name, out in jobs:
    arcpy.ddd.RegularizeBuildingFootprint(gdb + "\\" + name, gdb + "\\" + name + "_reg", "RIGHT_ANGLES_AND_DIAGONALS", 0.8)
    feats = []
    with arcpy.da.SearchCursor(gdb + "\\" + name + "_reg", ["SHAPE@"]) as c:
        for (s,) in c:
            if s:
                feats.append({"type": "Feature", "properties": {}, "geometry": s.__geo_interface__})
    json.dump({"type": "FeatureCollection", "features": feats}, open(out, "w"))
    print(name, "regularized", len(feats), flush=True)
print("DONE")
