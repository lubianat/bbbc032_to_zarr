import xml.etree.ElementTree as ET
import dask.array as da
import tifffile
from ome_zarr.classes.image import NgffImage, NgffMultiscales

import numpy as np
import zarr
from tqdm import tqdm

from ome_zarr import NgffMultiscales

img_path = "BBBC032_v1_new_api.ome.zarr"
ms = NgffMultiscales.from_ome_zarr(img_path)


labels_tif = tifffile.TiffFile("BBBC032_v1_DatasetGroundTruth.tif")
store_labels_tif = labels_tif.aszarr()
labels = da.from_zarr(store_labels_tif)
labels_multiscale = NgffMultiscales(
    image=NgffImage(
        data=labels,
        axes="zyx",
        axes_units={"z": "micrometer", "y": "micrometer", "x": "micrometer"},
        scale={"x": 0.101, "y": 0.101, "z": 0.5},
        name="BBBC032_v1_labels",
    )
)

ms.labels = labels_multiscale

# rewrite in place with labels
out_path = "BBBC032_v1_new_api.ome.zarr"
ms.to_ome_zarr(out_path, version="0.5")
