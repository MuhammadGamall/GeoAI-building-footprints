import arcpy, time, json
arcpy.CheckOutExtension("ImageAnalyst")
arcpy.env.overwriteOutput = True
arcpy.env.processorType = "GPU"
model = r"D:\geoai\esri\models\PalmTreeDetection.dlpk"
img = r"D:\geoai\palms\oam\sindh_b.tif"
for cell in [0.15, 0.2, 0.1, 0.07]:
    arcpy.env.cellSize = cell
    out = r"D:\geoai\palms\palms.gdb\full_%d" % round(cell*100)
    t = time.time()
    arcpy.ia.DetectObjectsUsingDeepLearning(img, out, model, "padding 100;batch_size 4;threshold 0.2", "NMS", "Confidence", "Class", 0.3, "PROCESS_AS_MOSAICKED_IMAGE")
    b = []
    with arcpy.da.SearchCursor(out, ["SHAPE@","Confidence"]) as cur:
        for shp, c in cur:
            e = shp.extent; b.append([e.XMin, e.YMin, e.XMax, e.YMax, c])
    json.dump(b, open(r"D:\geoai\palms\full_%d.json" % round(cell*100), "w"))
    print(cell, "n", len(b), "sec", round(time.time()-t), flush=True)
