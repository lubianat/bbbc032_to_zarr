import tifffile
import dask.array as da
import zarr
import json
from ome_zarr.writer import write_labels

# --- Load ground truth lazily ---
tif = tifffile.TiffFile("BBBC032_v1_DatasetGroundTruth.tif")
store = tif.aszarr()
labels = da.from_zarr(store)
print(labels.shape, labels.dtype)
labels = labels.rechunk({0: 32, 1: -1, 2: -1})

# --- Write labels — let write_labels create the groups ---
root = zarr.open_group("BBBC032_v1.ome.zarr", mode="r+")

# Pull transforms from the image multiscales, stripping the c axis (index 0)
img_ms = root.attrs["ome"]["multiscales"][0]
label_transforms = [
    [{"type": "scale", "scale": ds["coordinateTransformations"][0]["scale"][1:]}]
    for ds in img_ms["datasets"]
]

write_labels(
    labels,
    root,
    name="nuclei",
    axes="zyx",
    chunks=(32, 256, 256),
    coordinate_transformations=label_transforms,
)
print("Label data written.")

# --- Inspect what was created ---
print("Root keys:", list(root.keys()))
labels_grp = root["labels"]
print("labels/ keys:", list(labels_grp.keys()))
nuclei_grp = labels_grp["nuclei"]
print("labels/nuclei/ keys:", list(nuclei_grp.keys()))

print("\nlabels/ attrs:", json.dumps(dict(labels_grp.attrs), indent=2))
print("\nlabels/nuclei/ attrs:", json.dumps(dict(nuclei_grp.attrs), indent=2))

# --- Verify label transforms ---
print("\nLabel coordinate transformations per level:")
for ds in nuclei_grp.attrs["ome"]["multiscales"][0]["datasets"]:
    print(f"  {ds['path']}: {ds['coordinateTransformations']}")
