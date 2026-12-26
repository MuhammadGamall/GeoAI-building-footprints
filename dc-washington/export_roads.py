import arcpy, os
arcpy.CheckOutExtension("ImageAnalyst"); arcpy.CheckOutExtension("3D")
arcpy.env.overwriteOutput = True
arcpy.env.processorType = "GPU"
base = r"D:\geoai\dc"
gdb = base + r"\dc.gdb"


def export(name):
    fc = gdb + "\\" + name
    out = base + r"\out\%s.geojson" % name
    if os.path.exists(out):
        os.remove(out)
    arcpy.conversion.FeaturesToJSON(fc, out, geoJSON="GEOJSON", outputToWGS84="KEEP_INPUT_SR")
    print(name, arcpy.management.GetCount(fc)[0], flush=True)


for name in ["bld_15", "bld_30", "pool", "car", "tree"]:
    if arcpy.Exists(gdb + "\\" + name):
        export(name)
for name in ["bld_15", "bld_30"]:
    try:
        arcpy.ddd.RegularizeBuildingFootprint(gdb + "\\" + name, gdb + "\\" + name + "_reg", "RIGHT_ANGLES",
                                              "0.6 Meters", precision=0.15)
        export(name + "_reg")
    except Exception as e:
        print("reg ERR", str(e)[:300], flush=True)
for cell in (0.3, 0.6):
    arcpy.env.cellSize = cell
    try:
        out = arcpy.ia.ClassifyPixelsUsingDeepLearning(base + r"\rgb2023.tif", r"D:\geoai\esri\models\Roads_NA.dlpk",
                                                      "padding 64;batch_size 4",
                                                      "PROCESS_AS_MOSAICKED_IMAGE")
        out.save(base + r"\out\roads_%d.tif" % int(cell * 100))
        print("roads", cell, "ok", flush=True)
    except Exception as e:
        print("roads", cell, "ERR", str(e)[:600], flush=True)
print("DONE", flush=True)
