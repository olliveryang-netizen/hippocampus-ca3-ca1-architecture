import os
import struct
import zlib
import numpy as np

GRID_DIR = "/Users/yangyu/.gemini/antigravity/scratch/hippocampus-ca3-ca1-fos-sex/data/allen_grids"

def read_nrrd(path):
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline()
            if not line:
                break
            s = line.decode("ascii", errors="replace").strip()
            if s == "":
                break
            if ":" in s and not s.startswith("#"):
                k, v = s.split(":", 1)
                header[k.strip()] = v.strip()
        raw = f.read()
    if header.get("encoding", "") == "gzip":
        raw = zlib.decompress(raw, 16 + zlib.MAX_WBITS)
    sizes = [int(x) for x in header["sizes"].split()]
    dtype_map = {
        "uint32": "<u4", "unsigned int": "<u4",
        "int32": "<i4", "uint16": "<u2", "uint8": "<u1", "float": "<f4"
    }
    dt = dtype_map.get(header["type"], "<u4")
    arr = np.frombuffer(raw, dtype=dt)
    # NRRD stores Fortran order (first axis varies fastest)
    arr = arr.reshape(tuple(sizes), order="F")
    return header, arr

def read_raw_grid(raw_path, dims):
    arr = np.fromfile(raw_path, dtype="<f4")
    return arr.reshape(dims, order="F")

hdr, annot = read_nrrd(os.path.join(GRID_DIR, "annotation_100.nrrd"))
print("Annotation header:", hdr)
print("Annotation shape:", annot.shape)
for sid, name in [(382, "CA1"), (407, "CA1sp"), (463, "CA3"), (495, "CA3sp")]:
    cnt = np.sum(annot == sid)
    print(f"  Structure {sid} ({name}) voxels: {cnt}")

# Check connectivity grid alignment
conn = read_raw_grid(os.path.join(GRID_DIR, "conn_F_Grik4_177606858_density.raw"), (132, 80, 114))
ca1_mask_100 = np.isin(annot, [382, 407])
ca3_mask_100 = np.isin(annot, [463, 495])
print("Conn F_Grik4 mean in CA1:", conn[ca1_mask_100].mean(), "in CA3:", conn[ca3_mask_100].mean(), "outside HPF:", conn[~(ca1_mask_100 | ca3_mask_100)].mean())

# Check ISH 200um (67, 41, 58) alignment by resampling to (132, 80, 114) or block-averaging annotation_100
# Note: in Allen Reference Space, 200um ISH grid has origin (0,0,0) and spacing 200um (coords 0..66 -> 0..13200um),
# while 100um CCFv3 has coords 0..131 -> 0..13100um! So voxel i in 100um corresponds to i/2.0 in 200um!
from scipy.ndimage import map_coordinates
coords = np.meshgrid(np.arange(132)*0.5, np.arange(80)*0.5, np.arange(114)*0.5, indexing="ij")

for label, fname in [("Wfs1 (CA1 marker)", "ish_Wfs1_74881161_energy.raw"), ("Bok (CA3 marker)", "ish_Bok_71064032_energy.raw"), ("Fos", "ish_Fos_79912554_energy.raw")]:
    ish = read_raw_grid(os.path.join(GRID_DIR, fname), (67, 41, 58))
    # Mask missing (-1)
    valid = (ish >= 0)
    ish_clean = np.where(valid, ish, 0.0)
    ish_100 = map_coordinates(ish_clean, coords, order=1, mode="nearest")
    val_100 = map_coordinates(valid.astype(float), coords, order=0, mode="nearest") > 0.5
    m_ca1 = ca1_mask_100 & val_100
    m_ca3 = ca3_mask_100 & val_100
    print(f"  {label}: CA1 mean={ish_100[m_ca1].mean():.3f} (n={m_ca1.sum()}), CA3 mean={ish_100[m_ca3].mean():.3f} (n={m_ca3.sum()})")
