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


def filter_frames(x, candidates, threshold=64, radius=2, edge_rows=32, pattern_mask=0x7F, pattern_value=0x7C,
                  filter_reference_rows=False, return_flags=False):
    """x: int16 [F, H, W]; returns (filtered copy, number of replaced pixels) or, with return_flags, (copy, n, bool flags [F,H,W]).
    filter_reference_rows: the edge_rows reference rows at the top of the top half / bottom of the bottom half are filtered too,
    each block as its own region (neighbours never cross into the imaging rows)."""
    if not 1 <= radius <= 4:
        raise ValueError("radius must be 1..4")
    y = x.copy()
    n_frames, height, width = y.shape
    half = height // 2
    replaced = 0
    flags = np.zeros(y.shape, bool)
    cand = candidates != 0
    for phase in range(3):
        for row in range(phase, height, 3):
            if row < edge_rows:
                start, end = 0, edge_rows
            elif row < half:
                start, end = edge_rows, half
            elif row < height - edge_rows:
                start, end = half, height - edge_rows
            else:
                start, end = height - edge_rows, height
            if (row < edge_rows or row >= height - edge_rows) and not filter_reference_rows:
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
                flags[f_idx, row, cols[c_idx]] = True
                replaced += int(replace.sum())
    return (y, replaced, flags) if return_flags else (y, replaced)
