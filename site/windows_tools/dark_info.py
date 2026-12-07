"""READ-ONLY (runs ON igx-daq2): metadata and quality of the newest dark (or the file given): what the dark builder recorded about how it was taken."""
import glob, json, os, sys
import h5py
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob(os.path.expanduser("~/jrenner/stem_daqiri_run/bursts/darks/dark_*.h5")), key=os.path.getmtime)
print("dark file:", path)
with h5py.File(path, "r") as f:
    ds = f["/processed"]
    print("shape", ds.shape, "datasets", list(f.keys()))
    raw = ds.attrs.get("dark_meta_json")
    if raw is None:
        print("dark_meta_json: NONE (built by an older dark builder)")
    else:
        meta = json.loads(raw if isinstance(raw, str) else raw.decode())
        ctx = meta.get("context") or {}
        tiles = ctx.get("tile_ids")
        print("burst stage      :", meta.get("burst_stage"))
        print("bad-pixel filter :", meta.get("bad_pixel_filter"))
        print("sensor map       :", meta.get("sensor_remap"))
        print("tiles            :", None if tiles is None else f"{len(tiles)} tile ids {tiles[:3]}...{tiles[-3:]}")
        print("master_only      :", ctx.get("master_only"), "| flags at the time: dark", ctx.get("subtract_dark_frame"), "BLR", ctx.get("apply_blr_correction"))
        print("created (UTC)    :", meta.get("created_utc"))
    attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in ds.attrs.items() if k.startswith("take_dark_") and k != "take_dark_summary_json"}
    for k in ("take_dark_frames_used", "take_dark_noise_median", "take_dark_noise_p99", "take_dark_blinker_pixels", "take_dark_coverage", "take_dark_source_burst", "take_dark_residual_median", "take_dark_residual_noise"):
        if k in attrs:
            print(f"{k[10:]:18s}:", attrs[k])
    d = ds[...].reshape(1024, 3840)
    print("non-zero pixels  :", f"{np.count_nonzero(d) / d.size:.3f}", "| mean of non-zero", f"{d[d != 0].mean():.1f}" if np.any(d) else "-")
