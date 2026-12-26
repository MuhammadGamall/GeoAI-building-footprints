"""Esri pretrained car detector on the DC bank mosaics (run with ArcGIS python)."""
import arcpy, os, time
arcpy.CheckOutExtension("ImageAnalyst")
arcpy.env.overwriteOutput = True
arcpy.env.processorType = "GPU"
B = r"D:\geoai\bank"
os.makedirs(B + r"\out", exist_ok=True)
gdb = B + r"\out\det.gdb"
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(B + r"\out", "det.gdb")
for theme in ("dc_downtown", "dc_railyard", "dc_residential", "dc_construction"):
    t = time.time()
    arcpy.env.cellSize = 0.15
    fc = gdb + "\\car_" + theme
    if arcpy.Exists(fc) and int(arcpy.management.GetCount(fc)[0]) > 0:
        arcpy.conversion.FeaturesToJSON(fc, B + r"\out\car_%s.geojson" % theme, geoJSON="GEOJSON", outputToWGS84="KEEP_INPUT_SR")
        print(theme, arcpy.management.GetCount(fc)[0], "(existing)", flush=True)
        continue
    try:
        arcpy.ia.DetectObjectsUsingDeepLearning(B + r"\mosaic\%s.tif" % theme, fc, r"D:\geoai\esri\models\Car_USA.dlpk",
                                                "padding 64;batch_size 4;threshold 0.5", "NMS", "Confidence",
                                                "Class", 0.1, "PROCESS_AS_MOSAICKED_IMAGE")
        arcpy.conversion.FeaturesToJSON(fc, B + r"\out\car_%s.geojson" % theme, geoJSON="GEOJSON",
                                        outputToWGS84="KEEP_INPUT_SR")
        print(theme, arcpy.management.GetCount(fc)[0], "sec", round(time.time() - t), flush=True)
    except Exception as e:
        print(theme, "ERR", str(e)[:500], flush=True)
print("DONE", flush=True)

