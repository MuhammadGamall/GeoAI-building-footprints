import arcpy, os, time
arcpy.CheckOutExtension("ImageAnalyst"); arcpy.CheckOutExtension("3D")
arcpy.env.overwriteOutput = True
arcpy.env.processorType = "GPU"
base = r"D:\geoai\dc"
M = r"D:\geoai\esri\models"
gdb = base + r"\dc.gdb"
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(base, "dc.gdb")
img = base + r"\rgb2023.tif"
os.makedirs(base + r"\out", exist_ok=True)


def export(fc, name):
    arcpy.conversion.FeaturesToJSON(fc, base + r"\out\%s.geojson" % name, geoJSON="GEOJSON",
                                    outputToWGS84="KEEP_INPUT_CRS")


def objects(name, model, cell, args):
    fc = gdb + "\\" + name
    arcpy.env.cellSize = cell
    t = time.time()
    try:
        arcpy.ia.DetectObjectsUsingDeepLearning(img, fc, M + "\\" + model, args, "NMS", "Confidence",
                                                "Class", 0.1, "PROCESS_AS_MOSAICKED_IMAGE")
        export(fc, name)
        print(name, arcpy.management.GetCount(fc)[0], "sec", round(time.time() - t), flush=True)
        return fc
    except Exception as e:
        print(name, "ERR", str(e)[:600], flush=True)


for cell in (0.15, 0.3):
    fc = objects("bld_%d" % int(cell * 100), "BuildingFootprint_USA.dlpk", cell,
                 "padding 128;batch_size 4;threshold 0.5")
    if fc:
        try:
            arcpy.ddd.RegularizeBuildingFootprint(fc, fc + "_reg", "RIGHT_ANGLES", "0.6 Meters", precision=0.15)
            export(fc + "_reg", "bld_%d_reg" % int(cell * 100))
        except Exception as e:
            print("reg ERR", str(e)[:300], flush=True)
objects("pool", "Pool_USA.dlpk", 0.15, "padding 64;batch_size 4;threshold 0.5")
objects("car", "Car_USA.dlpk", 0.15, "padding 64;batch_size 4;threshold 0.5")
objects("tree", "Tree_Detection.dlpk", 0.3, "padding 64;batch_size 4;threshold 0.5")

for cell in (0.3, 0.5):
    arcpy.env.cellSize = cell
    t = time.time()
    try:
        out = arcpy.ia.ClassifyPixelsUsingDeepLearning(img, M + r"\Roads_NA.dlpk",
                                                      "padding 128;batch_size 4",
                                                      "PROCESS_AS_MOSAICKED_IMAGE")
        out.save(base + r"\out\roads_%d.tif" % int(cell * 100))
        print("roads", cell, "sec", round(time.time() - t), flush=True)
    except Exception as e:
        print("roads", cell, "ERR", str(e)[:600], flush=True)
print("DONE", flush=True)
