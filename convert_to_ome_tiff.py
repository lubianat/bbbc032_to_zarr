import tifffile
import numpy as np

channel_files = [
    ("BBBC032_v1_dataset/BMP4blastocystC0.tif", "BMP4 (647)"),
    ("BBBC032_v1_dataset/BMP4blastocystC1.tif", "GAPDH (568)"),
    ("BBBC032_v1_dataset/BMP4blastocystC2.tif", "WGA (488)"),
    ("BBBC032_v1_dataset/BMP4blastocystC3.tif", "Hoechst (405)"),
]
channels = []
for path, _ in channel_files:
    print(f"Reading {path}...")
    channels.append(tifffile.imread(path))

channel_names = [name for _, name in channel_files]

# Stack → (C, Z, Y, X)
stack = np.stack(channels, axis=0)
print(stack.shape, stack.dtype)  # sanity check

# Save as OME-TIFF with metadata from https://bbbc.broadinstitute.org/BBBC032
tifffile.imwrite(
    "BBBC032_v1.ome.tif",
    stack,
    photometric="minisblack",
    metadata={
        "axes": "CZYX",
        "PhysicalSizeX": 103.424 / 1024,
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": 135.744 / 1344,
        "PhysicalSizeYUnit": "µm",
        "PhysicalSizeZ": 0.5,
        "PhysicalSizeZUnit": "µm",
        "Channel": {"Name": channel_names},
    },
)
