import json

import numpy as np
import zarr
from tqdm import tqdm

# --- Channel metadata ---
channels_meta = [
    ("BMP4 (647)", "FF00FF"),  # magenta
    ("GAPDH (568)", "FF0000"),  # red
    ("WGA (488)", "00FF00"),  # green
    ("Hoechst (405)", "0000FF"),  # blue
]

# --- Open existing OME-Zarr ---
z = zarr.open("BBBC032_v1.ome.zarr", mode="r+")
arr = z["s0"]  # calculate on highest resolution, (C, Z, Y, X)
n_channels, n_z = arr.shape[0], arr.shape[1]

# --- Compute omero rendering metadata (one slice at a time) ---
omero_channels = []
for i, (name, color) in enumerate(channels_meta):
    global_min = np.iinfo(np.int64).max
    global_max = np.iinfo(np.int64).min
    hist = np.zeros(65536, dtype=np.int64)
    for zi in tqdm(range(n_z), desc=name):
        sl = np.asarray(arr[i, zi])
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

# --- Write omero attrs ---
attrs = dict(z.attrs)
attrs["ome"]["omero"] = {
    "name": "BBBC032_v1",
    "channels": omero_channels,
    "rdefs": {"defaultT": 0, "defaultZ": n_z // 2, "model": "color"},
}
z.attrs.update(attrs)

print("\nDone! omero metadata:")
print(json.dumps(attrs["ome"]["omero"], indent=2))
