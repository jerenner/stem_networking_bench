"""READ-ONLY: length of the all-zero block at the start of receiver burst files (HDF5 [F,1024,3840], any dtype/stage).

Known 2026-12-07: rx0 raw int16 bursts start with EXACTLY 2^24 zero samples (= 32 MiB) ending inside row 273 of frame 4,
a memory-shaped block (not tile-shaped), rx1 bursts do not. For each file this prints receiver, stage, dtype, buckets and
the zero prefix in samples AND bytes, plus the zero prefix at the start of every bucket (frames_per_bucket) of the file:
  - prefix 2^24 samples in a float32 file  -> per-sample effect (data path);  2^23 samples (= 32 MiB) -> byte buffer effect
  - zeros at the start of every bucket -> bucket assembly/slot;  only the file start -> burst writer buffer
Writes/changes nothing. Usage: python zero_prefix.py file1.h5 [file2.h5 ...]"""
import sys

import numpy as np

try:
    import h5py
except ImportError:
    print("h5py is not importable with this python")
    sys.exit(1)


def text(value):
    return value.decode() if isinstance(value, bytes) else value


def zero_prefix(dataset, start_frame, end_frame):
    """Number of leading exact-zero samples from start_frame (stops at the first nonzero, at most end_frame)."""
    _, height, width = dataset.shape
    count = 0
    for frame in range(start_frame, end_frame):
        flat = np.asarray(dataset[frame]).ravel()
        nonzero = np.flatnonzero(flat)
        if nonzero.size:
            return count + int(nonzero[0])
        count += height * width
    return count


def main(paths):
    for path in paths:
        print("=" * 100)
        print(path)
        try:
            handle = h5py.File(path, "r")
        except Exception as error:  # noqa: BLE001
            print("  cannot open:", error)
            continue
        names = []
        handle.visititems(lambda name, obj: names.append(name) if isinstance(obj, h5py.Dataset) else None)
        if not names:
            print("  no dataset")
            continue
        dataset = handle[names[0]]
        if dataset.ndim != 3:
            print("  dataset", names[0], "shape", dataset.shape, "not [F,H,W]")
            continue
        frames, height, width = dataset.shape
        attrs = {key: text(value) for key, value in dataset.attrs.items()}
        per_bucket = int(attrs.get("frames_per_bucket", frames) or frames)
        item = dataset.dtype.itemsize
        print("  receiver", attrs.get("receiver_id"), "stage", attrs.get("processing_stage"), "dtype", dataset.dtype,
              "shape", dataset.shape, "buckets", attrs.get("buckets"), "first_frame", attrs.get("first_frame"),
              "remap", (attrs.get("sensor_remap") or "")[:40])
        for bucket_start in range(0, frames, per_bucket):
            bucket_end = min(frames, bucket_start + per_bucket)
            samples = zero_prefix(dataset, bucket_start, bucket_end)
            row, col = divmod(samples, width)
            note = ""
            if samples and (samples & (samples - 1)) == 0:
                note = "  <- exactly 2^%d samples" % (samples.bit_length() - 1)
            print("  bucket at frame %3d: zero prefix %10d samples = %11d bytes (%6.2f MiB) -> ends frame %d row %d col %d%s"
                  % (bucket_start, samples, samples * item, samples * item / 2**20,
                     bucket_start + row // height, row % height, col, note))
            if samples:
                frame = bucket_start + row // height
                if frame < bucket_end:
                    flat = np.asarray(dataset[frame]).ravel()
                    at = samples % (height * width)
                    print("    first nonzero values:", flat[at:at + 6].tolist(),
                          " values just before:", flat[max(0, at - 3):at].tolist())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
