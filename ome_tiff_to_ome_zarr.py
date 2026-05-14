import xml.etree.ElementTree as ET

import dask.array as da
import tifffile
from ome_zarr.writer import write_image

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

# --- Write OME-Zarr ---
n_levels = 5
coordinate_transformations = []
for level in range(n_levels):
    factor = 2**level
    coordinate_transformations.append(
        [{"type": "scale", "scale": [1.0, sz, sy * factor, sx * factor]}]
    )

write_image(
    data,
    "BBBC032_v1.ome.zarr",
    axes="czyx",
    coordinate_transformations=coordinate_transformations,
    chunks=(1, 32, 256, 256),
)

print("OME-Zarr written.")
