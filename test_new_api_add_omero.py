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
data = ms.images[0].data


# --- Channel metadata ---
channels_meta = [
    ("BMP4 (647)", "FF00FF"),  # magenta
    ("GAPDH (568)", "FF0000"),  # red
    ("WGA (488)", "00FF00"),  # green
    ("Hoechst (405)", "0000FF"),  # blue
]

# calculate on highest resolution, (C, Z, Y, X)
n_channels, n_z = data.shape[0], data.shape[1]

# --- Compute omero rendering metadata  (AI-supported)  ---
omero_channels = []
for i, (name, color) in enumerate(channels_meta):
    global_min = np.iinfo(np.int64).max
    global_max = np.iinfo(np.int64).min
    hist = np.zeros(65536, dtype=np.int64)
    for zi in tqdm(range(n_z), desc=name):
        sl = np.asarray(data[i, zi])
        global_min = min(global_min, int(sl.min()))
        global_max = max(global_max, int(sl.max()))
        np.add.at(hist, sl.ravel().clip(0, 65535), 1)
    cumsum = np.cumsum(hist)
    total = cumsum[-1]
    start = int(np.searchsorted(cumsum, total * 0.01))
    end = int(np.searchsorted(cumsum, total * 0.99))
    print(f"  {name}: min={global_min}, max={global_max}, start={start}, end={end}")
    omero_channels.append(
        {
            "active": True,
            "coefficient": 1,
            "color": color,
            "family": "linear",
            "inverted": False,
            "label": name,
            "window": {
                "min": global_min,
                "max": global_max,
                "start": start,
                "end": end,
            },
        }
    )

ms.omero = {"channels": omero_channels}
print(ms)
# writing to new file
out_path = "BBBC032_v1_new_api_with_omero.ome.zarr"
ms.to_ome_zarr(out_path, version="0.5")

# writing it in place (overwriting original)
out_path = "BBBC032_v1_new_api.ome.zarr"
ms.to_ome_zarr(out_path, version="0.5")
