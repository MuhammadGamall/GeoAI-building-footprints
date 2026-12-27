"""ArcGIS python: Esri USA model on the two new blind cities, then identical regularization for every set."""
import json, arcpy
X = r"D:\geoai\bank\blind2"
arcpy.env.overwriteOutput = True
arcpy.CheckOutExtension("ImageAnalyst"); arcpy.CheckOutExtension("3D")
arcpy.env.processorType = "GPU"
arcpy.env.cellSize = 0.15
gdb = X + r"\blind2.gdb"
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(X, "blind2.gdb")
SR = arcpy.SpatialReference(2193)


def load(name, path):
    fc = arcpy.management.CreateFeatureclass(gdb, name, "POLYGON", spatial_reference=SR)
    with arcpy.da.InsertCursor(fc, ["SHAPE@"]) as c:
        for f in json.load(open(path))["features"]:
            rings = arcpy.Array([arcpy.Array([arcpy.Point(*p[:2]) for p in r]) for r in f["geometry"]["coordinates"]])
            c.insertRow([arcpy.Polygon(rings, SR)])


for city in ("hamilton", "dunedin"):
    arcpy.ia.DetectObjectsUsingDeepLearning(X + "\\" + city + ".tif", gdb + "\\" + city + "_esri",
                                            r"D:\geoai\esri\models\BuildingFootprint_USA.dlpk",
                                            "padding 128;batch_size 4;threshold 0.5", "NMS", "Confidence", "Class", 0.1,
                                            "PROCESS_AS_MOSAICKED_IMAGE")
    print(city, "esri detections", arcpy.management.GetCount(gdb + "\\" + city + "_esri")[0], flush=True)
    for m in ("bunyan", "bunyanold"):
        load(city + "_" + m, X + "\\" + city + "_" + m + ".geojson")
    for m in ("esri", "bunyan", "bunyanold"):
        n = city + "_" + m
        arcpy.ddd.RegularizeBuildingFootprint(gdb + "\\" + n, gdb + "\\" + n + "_reg", "RIGHT_ANGLES_AND_DIAGONALS", 0.8)
        feats = []
        with arcpy.da.SearchCursor(gdb + "\\" + n + "_reg", ["SHAPE@"]) as c:
            for (s,) in c:
                if s:
                    feats.append({"type": "Feature", "properties": {}, "geometry": s.__geo_interface__})
        json.dump({"type": "FeatureCollection", "features": feats}, open(X + "\\" + n + "_reg.geojson", "w"))
        print(n, "regularized", len(feats), flush=True)
print("DONE")
