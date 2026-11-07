"""CPU reference of the receiver's bad-pixel filter (cpp_daqiri/common/stem_kernels.cu stem_bad_pixel_filter_int16).

Exact semantics (the CUDA kernel must match this bit for bit):
  candidates[row, col] != 0, (value & 0xFFFF & pattern_mask) == pattern_value  (defaults 0x7F / 0x7C = the 128k-4 dot words,
  negative values included), row inside its half's imaging rows (top half [edge_rows, H/2), bottom half [H/2, H-edge_rows)),
  and |value - median| > threshold, where median = median of the same-column pixels within +-radius rows (self excluded, exact
  zeros = zero-filled missing data excluded, clipped to the imaging rows of the half; even count -> floor of the mean of the
  middle two; no valid neighbour -> pixel is left alone).
  Rows are processed in three phases (row % 3 == 0, 1, 2): a later phase sees the replacements of an earlier one.
Used by the offline tests and by the on-hardware comparison (compare_bad_pixel_burst.py)."""
import numpy as np

H, W = 1024, 3840


def filter_frames(x, candidates, threshold=64, radius=2, edge_rows=32, pattern_mask=0x7F, pattern_value=0x7C):
    """x: int16 [F, H, W]; returns (filtered copy, number of replaced pixels)."""
    if not 1 <= radius <= 4:
        raise ValueError("radius must be 1..4")
    y = x.copy()
    n_frames, height, width = y.shape
    half = height // 2
    replaced = 0
    cand = candidates != 0
    for phase in range(3):
        for row in range(phase, height, 3):
            start, end = (edge_rows, half) if row < half else (half, height - edge_rows)
            if row < start or row >= end:
                continue
            cols = np.nonzero(cand[row])[0]
            if len(cols) == 0:
                continue
            v = y[:, row, cols].astype(np.int32)                         # [F, nc]
            hit = ((v & 0xFFFF & pattern_mask) == pattern_value)
            if not hit.any():
                continue
            neigh = []
            for d in range(1, radius + 1):
                if row >= start + d:
                    neigh.append(y[:, row - d, cols].astype(np.int32))
                if row + d < end:
                    neigh.append(y[:, row + d, cols].astype(np.int32))
            if not neigh:
                continue
            nb = np.stack(neigh, axis=-1)                                # [F, nc, k]
            valid = nb != 0
            count = valid.sum(axis=-1)
            big = np.where(valid, nb, np.int32(1 << 20))
            big.sort(axis=-1)                                           # invalid (sentinel) at the end
            k = nb.shape[-1]
            idx_hi = np.clip(count // 2, 0, k - 1)
            idx_lo = np.clip(count // 2 - 1, 0, k - 1)
            odd = (count & 1) == 1
            hi = np.take_along_axis(big, idx_hi[..., None], axis=-1)[..., 0]
            lo = np.take_along_axis(big, idx_lo[..., None], axis=-1)[..., 0]
            median = np.where(odd, hi, (lo + hi) >> 1)
            replace = hit & (count > 0) & (np.abs(v - median) > threshold)
            if replace.any():
                f_idx, c_idx = np.nonzero(replace)
                y[f_idx, row, cols[c_idx]] = median[f_idx, c_idx].astype(np.int16)
                replaced += int(replace.sum())
    return y, replaced
