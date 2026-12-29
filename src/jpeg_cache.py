"""Compressed frame cache: one <video>.jpgs file per video, every frame a JPEG (quality 95, 4:4:4).

Layout: int64 n | int64 offsets[n + 1] | JPEG bytes. About 15% of the size of the uint8 .npy cache.
JpegVideo behaves like the memory-mapped .npy array for reading: .shape, len(), v[i], v[[i, j]], v[a:b].
"""
import hashlib, io, os
import numpy as np
from PIL import Image

QUALITY = 95


def encode(img):
    b = io.BytesIO(); Image.fromarray(img).save(b, "JPEG", quality=QUALITY, subsampling=0)
    return b.getvalue()


def npy_sha256(a):
    """Checksum of the .npy file that would hold this array: comparable with data_manifest/."""
    b = io.BytesIO(); np.save(b, a)
    return hashlib.sha256(b.getvalue()).hexdigest()


def write_video(path, jpegs):
    off = np.cumsum([0] + [len(j) for j in jpegs], dtype=np.int64); tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(np.int64(len(jpegs)).tobytes()); f.write(off.tobytes()); f.write(b"".join(jpegs))
    os.replace(tmp, path)


class JpegVideo:
    def __init__(self, path):
        self.b = np.memmap(path, np.uint8, "r"); n = int(self.b[:8].view(np.int64)[0])
        self.off = np.array(self.b[8:8 * (n + 2)].view(np.int64)); self.start = 8 * (n + 2)
        assert len(self.off) == n + 1 and self.start + self.off[-1] == len(self.b), f"damaged file {path}"
        self.shape = (n, *self._frame(0).shape)

    def _frame(self, i):
        with Image.open(io.BytesIO(self.b[self.start + self.off[i]:self.start + self.off[i + 1]].tobytes())) as im:
            return np.asarray(im)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self._frame(range(len(self))[idx])
        ids = np.arange(len(self))[idx]
        u, inv = np.unique(ids, return_inverse=True)      # replicated first frames are decoded once
        return np.stack([self._frame(i) for i in u])[inv]


def open_video(cache_dir, vid):
    p = os.path.join(cache_dir, vid)
    return JpegVideo(p + ".jpgs") if os.path.exists(p + ".jpgs") else np.load(p + ".npy", mmap_mode="r")
