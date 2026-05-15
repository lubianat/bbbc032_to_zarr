import xml.etree.ElementTree as ET
import dask.array as da
import tifffile
from ome_zarr.classes.image import NgffImage, NgffMultiscales

import numpy as np
import zarr
from tqdm import tqdm

# --- Read OME-TIFF lazily ---
tif = tifffile.TiffFile("BBBC032_v1.ome.tif")
store = tif.aszarr()
data = da.from_zarr(store)
print(data.shape, data.dtype, data.nbytes / 1e9, "GB")
data = data.rechunk({0: 1, 1: 32, 2: -1, 3: -1})

# --- Parse physical sizes from OME-XML ---
root = ET.fromstring(tif.ome_metadata)
pixels = next(el for el in root.iter() if el.tag.endswith("Pixels"))
sx = float(pixels.attrib["PhysicalSizeX"])
sy = float(pixels.attrib["PhysicalSizeY"])
sz = float(pixels.attrib["PhysicalSizeZ"])

# --- Write OME-Zarr (new API) ---
img = NgffImage(
    data=data,
    axes="czyx",
    axes_units={"c": None, "z": "micrometer", "y": "micrometer", "x": "micrometer"},
    scale={"x": sx, "y": sy, "z": sz},
    name="BBBC032_v1",
)


multiscale = NgffMultiscales(image=img)
multiscale.to_ome_zarr("BBBC032_v1_new_api.ome.zarr", version="0.5")
print("OME-Zarr written.")
