import logging
import random
import os
import numpy as np
import glob
import das4whales as dw
from collections import defaultdict
from fractions import Fraction
from tqdm import tqdm
import scipy.signal as sp
from scipy.ndimage import gaussian_filter1d
from multiprocessing import Pool
# near the top of features.py, after the other imports
from daswhaledetect import patches
patches.apply()

from daswhaledetect.utils import sanitize_filename
from daswhaledetect.dataload import (
    parse_datetime_from_path,
    segment_matches_requested,
)
from daswhaledetect.evaluate import (
    plot_bad_channel_fraction,
    plot_bad_channel_matrix,
    plot_spectrum_detrended,
    plot_fk_before_after
)


logger = logging.getLogger("daswhaledetect.features")

_npz_listing_cache = {}

def _npz_names(npz_dir):
    if npz_dir not in _npz_listing_cache:
        try:
            _npz_listing_cache[npz_dir] = [
                e.name for e in os.scandir(npz_dir)
                if e.name.endswith("_fk_processed.npz") and not e.name.startswith(".")
            ]
        except FileNotFoundError:
            _npz_listing_cache[npz_dir] = []
    return _npz_listing_cache[npz_dir]

def file_already_processed(fp, npz_dir):
    _, dt_tag = parse_datetime_from_path(fp)
    timestamp_file = dt_tag if dt_tag else "unknownDate_unknownTime"
    prefix = sanitize_filename(str(timestamp_file))
    return any(name.startswith(prefix) for name in _npz_names(npz_dir))

def get_resample_factors(orig_fs, target_fs, max_denominator = 10000):
    """ work out whole-number up/down ratio needed for resampling from orig fs to target orig_fs

    e.g 500 hz -> 256 hz becomes 256/500, reduced to its simplest equivalent ratio"""

    frac= Fraction(str(target_fs / orig_fs)).limit_denominator(max_denominator)
    return frac.numerator, frac.denominator

def resample_trace_to_target_fs(trace, tx, orig_fs, target_fs, pad_seconds=2.0):
    """resample trace from orig sample rate to shared target rate, to make files for publication all
    more comparable

    pad trace with mirrored copy of itself before resampling, then trim padding back afterwards (reduce edge effects)"""

    orig_fs = float(orig_fs)
    target_fs = float(target_fs)

    if orig_fs <= 0 or target_fs <= 0:
        raise ValueError(f"sampling rates must be positive. Orig fs= {orig_fs}, target fs= {target_fs}")

    # if fs already the same, nothing to do
    if np.isclose(orig_fs, target_fs, rtol=0, atol=1e-9):
        if tx is None or len(tx) != trace.shape[1]:
            tx_new = np.arange(trace.shape[1], dtype=np.float64) / target_fs
        else:
            tx_new = np.asarray(tx, dtype=np.float64)
        return trace.astype(np.float32, copy=False), tx_new, target_fs

    # pad both edges for a softer edge
    pad_samples = int(pad_seconds * orig_fs)
    trace_padded = np.pad(trace, ((0, 0), (pad_samples, pad_samples)), mode='reflect')

    # actually resample the padded trace using the whole-number ratio above
    up, down = get_resample_factors(orig_fs, target_fs)
    trace_rs_padded = sp.resample_poly(trace_padded, up, down, axis=1).astype(np.float32)

    # Strip the padding back off in the resampled domain, since the
    # padding length in samples changes when the sample rate changes.
    pad_samples_rs = int(pad_seconds * target_fs)
    trace_rs = trace_rs_padded[:, pad_samples_rs:-pad_samples_rs]

    # New time axis at the new rate, starting wherever the original did
    t0 = 0.0
    if tx is not None and len(tx) > 0:
        t0 = float(tx[0])
    tx_rs = t0 + (np.arange(trace_rs.shape[1], dtype=np.float64) / target_fs)

    return trace_rs, tx_rs, target_fs

def channel_block_scores(trace, fs, block_length_s):
    """
    chop files into 1s blocks, score each channel in every block, to find unusually
    high energy relative to the other channels in the same block

    flags channels that are persistently noisy, rather than those briefly pickign up
    real signals
    """
    n_channels, nt = trace.shape
    block_len = max(1, int(round(block_length_s * fs)))
    n_blocks = nt // block_len
    if n_blocks < 1:
        raise ValueError("File too short for requested block length")

    # keep whole numbers of blocks, drop leftover samples that dont fill a full block
    trace_use = trace[:, :n_blocks * block_len]
    blocks = trace_use.reshape(n_channels, n_blocks, block_len)

    energy = np.mean(blocks.astype(np.float64) ** 2, axis=2)
    loge = np.log10(energy + 1e-12)  # log scale, so very different magnitudes compare fairly

    # score each time block independently (comparing channel energy against other channels within the same block)
    zmat = np.zeros_like(loge, dtype=float)
    for b in range(n_blocks):
        zmat[:, b] = robust_zscore(loge[:, b])
    return zmat

def robust_zscore(x):
    """
    z score using median and MAD (median absolute deviation) to catch 'bad channels' -
    the ones noisy throughout the whole file
    """
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad == 0 or not np.isfinite(mad):
        return np.zeros_like(x, dtype=float)
    # 0.6745 rescales MAD so it behaves like a standard deviation would
    # for normally-distributed data.
    return 0.6745 * (x - med) / mad

def suppress_bad_channels(trace, bad_idx, mode="interp"):
    """
    replaces bad channels with something less disruptive before later processing

    mode= zero: set bad channels to 0 (tried, was fine)
    mode= interp: replace each bad channel with the average of it immediate neighbours
    to avoid it being full of gaps (worked better)

    """
    bad_idx = np.asarray(bad_idx, dtype=int)
    if bad_idx.size == 0:
        return trace

    trace = trace.copy()  # don't modify the caller's array in place
    keep = bad_idx[(bad_idx >= 0) & (bad_idx < trace.shape[0])]
    if keep.size == 0:
        return trace

    if mode == "zero":
        trace[keep, :] = 0.0
    elif mode == "interp":
        for idx in keep:
            if idx == 0:
                trace[idx, :] = trace[idx + 1, :]
            elif idx == trace.shape[0] - 1:
                trace[idx, :] = trace[idx - 1, :]
            else:
                trace[idx, :] = 0.5 * (trace[idx - 1, :] + trace[idx + 1, :])
    else:
        raise ValueError(f"unknown suppression mode: {mode}")

    return trace

def drop_bad_channels(trace, dist, bad_idx):
    """
    Remove bad channels entirely instead of interpolating/zeroing them.
    Shrinks the channel axis, so `dist` stays paired with the channels that
    remain -- the result is no longer evenly spaced in space, which is what
    the Lomb-Scargle spatial transform needs.

    Call this ONCE per file, before segmenting / resampling -- bad_idx is
    estimated per day/group, so it's constant across every segment and
    window in this file. Returns trace_kept, dist_kept, kept_idx (positions
    in the ORIGINAL channel indexing, useful for bookkeeping).
    """
    n_channels = trace.shape[0]
    bad_idx = np.asarray(bad_idx, dtype=int)
    bad_idx = bad_idx[(bad_idx >= 0) & (bad_idx < n_channels)]
    keep_mask = np.ones(n_channels, dtype=bool)
    keep_mask[bad_idx] = False
    kept_idx = np.where(keep_mask)[0]
    return trace[keep_mask, :], dist[keep_mask], kept_idx

from scipy.ndimage import distance_transform_edt

def build_channel_weights(n_channels, bad_idx, taper_channels=3): # eights next to a bad channel go 0, 0.15, 0.5, 0.85, 1
    """
    Per-channel weights on the full regular grid: 0 for bad channels, 1 for
    good ones, with a half-Hann ramp over `taper_channels` good channels
    either side of each bad channel/gap. Bad channels stay exactly 0.
    """
    weights = np.ones(n_channels, dtype=np.float64)
    bad_idx = np.asarray(bad_idx, dtype=int)
    bad_idx = bad_idx[(bad_idx >= 0) & (bad_idx < n_channels)]
    if bad_idx.size == 0:
        return weights
    weights[bad_idx] = 0.0

    if taper_channels > 0:
        # distance (in channels) from each channel to the nearest bad one
        d = distance_transform_edt(weights > 0)
        ramp = 0.5 * (1 - np.cos(np.pi * d / (taper_channels + 1)))
        weights = np.where(d <= taper_channels, ramp, 1.0)

    return weights

def segments_from_annotations(dist_full, annotations, seg_len_m, step_ch, min_channels=8):
    """List mode: one segment per annotated fiber_segment (e.g. '050-069km_step10'),
    cut from the start km in the label to start + seg_len_m. Keyed by the
    annotation string so matching is exact."""
    dist = np.asarray(dist_full, dtype=float)
    segs = []
    for spec in sorted({a["fiber_segment"] for a in annotations}):
        start_km = int(spec.split("-")[0])
        lo_m, hi_m = start_km * 1000.0, start_km * 1000.0 + float(seg_len_m)
        idx = np.where((dist >= lo_m) & (dist < hi_m))[0]
        if idx.size < min_channels:
            continue
        lo, hi = int(idx.min()), int(idx.max()) + 1
        s_m, e_m = int(round(dist[lo:hi].min())), int(round(dist[lo:hi].max()))
        label = f"{s_m//1000:03d}-{e_m//1000:03d}km_step{int(step_ch)}"
        segs.append((slice(lo, hi, 1), (s_m, e_m, int(step_ch)), label, spec))
    return segs

def build_segments_from_dist(dist_m, requested_range_m, seg_len_m, min_channels=8):
    """split long cable into shorter spatial segments (using 20km here), so each block can be windowed/processed
    on its own
    """
    start_req_m, end_req_m, step_ch = requested_range_m
    dist = np.asarray(dist_m).astype(float)

    #too few channels/NaN dist values - bail
    if dist.size < min_channels or not np.all(np.isfinite(dist)):
        return []

    # in case dist runs high to low instead of low to high, flip so i can assume increasing distance
    if dist[0] > dist[-1]:
        dist_for_mask = dist[::-1]
        idx_map = np.arange(dist.size)[::-1]
    else:
        dist_for_mask = dist
        idx_map = np.arange(dist.size)

    in_req = (dist_for_mask >= float(start_req_m)) & (dist_for_mask <= float(end_req_m))
    if not np.any(in_req):
        return []

    idxs = np.where(in_req)[0]
    i0_req = int(idxs[0])
    i1_req = int(idxs[-1]) + 1
    dist_req = dist_for_mask[i0_req:i1_req]

    # go along the cable in seg_len_m-sized steps
    segs = []
    edge = float(start_req_m)
    last_edge = float(end_req_m)

    while edge < last_edge:
        edge_next = min(edge + float(seg_len_m), last_edge)
        mask = (dist_req >= edge) & (dist_req < edge_next)
        if np.any(mask):
            j0 = int(np.where(mask)[0][0])
            j1 = int(np.where(mask)[0][-1]) + 1
            ii0_sorted = i0_req + j0
            ii1_sorted = i0_req + j1
            if (ii1_sorted - ii0_sorted) >= min_channels:
                ii0 = int(idx_map[ii0_sorted])
                ii1 = int(idx_map[ii1_sorted - 1])
                lo = min(ii0, ii1)
                hi = max(ii0, ii1) + 1
                if (hi - lo) >= min_channels:
                    seg_start_m = int(round(np.nanmin(dist[lo:hi])))
                    seg_end_m = int(round(np.nanmax(dist[lo:hi])))
                    label = f"{seg_start_m//1000:03d}-{seg_end_m//1000:03d}km_step{int(step_ch)}"
                    segs.append((slice(lo, hi, 1), (seg_start_m, seg_end_m, int(step_ch)), label))
        edge = edge_next

    segs.sort(key=lambda x: x[1][0])
    return segs

def sliding_windows(nt, win_samples, hop_samples):
    """
    generates (start, end, window_index) tuples chopping a trace of length
    nt into overlapping windows, win_samples long, hop_samples apart.
    """
    widx = 0
    for start in range(0, nt - win_samples + 1, hop_samples):
        yield start, start + win_samples, widx
        widx += 1

# ================================================== #
# Bad channel estimation functions
# ================================================== #
def score_channels_worker(args):
    file_path, cfg = args
    try:
        md = dw.data_handle.get_acquisition_parameters(str(file_path), interrogator=cfg["interrogator"])
        selected_channels = [int(m // md["dx"]) for m in cfg["channel_range"]]
        selected_channels[2] = cfg["channel_range"][2]
        trace, tx, dist, _ = dw.data_handle.load_das_data(str(file_path), selected_channels, md, interrogator=cfg["interrogator"])
        trace, tx, fs = resample_trace_to_target_fs(trace, tx, md["fs"], cfg["features"]["target_fs"])

        zmat = channel_block_scores(trace, fs, cfg["bad_channel_estimation"]["block_length_s"])
        hot_blocks = zmat > cfg["bad_channel_estimation"]["per_block_z_thresh"]
        frac_hot_blocks = hot_blocks.mean(axis=1)
        persistent_this_file = frac_hot_blocks >= cfg["bad_channel_estimation"]["per_file_block_fraction_thresh"]
        return persistent_this_file.astype(np.uint8), dist
    except Exception as e:
        logger.warning("Bad-channel scoring failed for %s (%s); skipping", file_path, e)
        return None

def estimate_bad_channels_for_group(group_key, files_for_group, bad_dir, diag_dir, cfg):
    safe_group_key = sanitize_filename(group_key)
    summary_path = os.path.join(bad_dir, f"bad_channels_{safe_group_key}_summary.npz")

    if os.path.exists(summary_path):
        logger.info("Bad channels already estimated for %s, loading from %s", group_key, summary_path)
        cached = np.load(summary_path)
        return cached["bad_channel_indices"].astype(np.int32)
    
    rng = random.Random(cfg["bad_channel_estimation"]["random_seed"])
    sample_files = rng.sample(files_for_group,min(cfg["bad_channel_estimation"]["n_sample_files_per_day"],len(files_for_group)))

    logger.info("Estimating bad channels for %s using %d files with %d workers",group_key,len(sample_files),cfg["n_workers"])
    tasks = [(fp, cfg) for fp in sample_files]

    with Pool(cfg["n_workers"]) as pool:
        results = list(
            tqdm(pool.imap(score_channels_worker, tasks),total=len(tasks),desc=f"Selected channels ({group_key})",unit="file")
        )

    per_file_persistent = []
    dist_ref = None

    for result in results:
        if result is None:
            continue
        persistent, dist = result
        per_file_persistent.append(persistent)
        if dist_ref is None:
            dist_ref = dist

    if not per_file_persistent:
        raise RuntimeError(f"All {len(sample_files)} sampled files failed to read for group {group_key}; cannot estimate bad channels for this day.")

    persistent_matrix = np.vstack(per_file_persistent)
    
    frac_files_persistent = persistent_matrix.mean(axis=0)
    bad_idx = np.where(frac_files_persistent >=cfg["bad_channel_estimation"]["across_file_fraction_thresh"])[0]

    # ----- save txt / npz / plots -----
    safe_group_key = sanitize_filename(group_key)
    txt_path = os.path.join(bad_dir, f"bad_channels_{safe_group_key}.txt")
    with open(txt_path, "w") as f:
        for idx in bad_idx:
            f.write(f"{idx}\t{dist_ref[idx]:.3f}\n")

    np.savez_compressed(
        os.path.join(bad_dir, f"bad_channels_{safe_group_key}_summary.npz"),
        bad_channel_indices=bad_idx.astype(np.int32),
        bad_channel_dist_m=dist_ref[bad_idx].astype(np.float32),
        frac_files_persistent=frac_files_persistent.astype(np.float32),
        dist_m=dist_ref.astype(np.float32),
        n_sample_files=len(sample_files),
        block_length_s=float(cfg["bad_channel_estimation"]["block_length_s"]),
        per_block_z_thresh=float(cfg["bad_channel_estimation"]["per_block_z_thresh"]),
        per_file_block_fraction_thresh=float(cfg["bad_channel_estimation"]["per_file_block_fraction_thresh"]),
        across_file_fraction_thresh=float(cfg["bad_channel_estimation"]["across_file_fraction_thresh"]),
        target_fs=float(cfg["features"]["target_fs"]),
    )
    logger.info("Saved bad channel summary for %s to %s", group_key, txt_path)

    plot_bad_channel_fraction(dist_ref, frac_files_persistent, cfg["bad_channel_estimation"]["across_file_fraction_thresh"], group_key, diag_dir)
    plot_bad_channel_matrix(persistent_matrix, group_key, diag_dir)

    return bad_idx.astype(np.int32)

def list_day_folder_files(fps_for_day, day_key):
    """
    Return every data file on disk for this day, not just the annotated ones.
    Looks in the folder(s) holding the annotated files for this day, keeps the
    same file extension(s), and drops files whose timestamp is a different day
    (in case a folder holds more than one day).
    """
    folders = sorted({os.path.dirname(os.path.abspath(fp)) for fp in fps_for_day})
    exts = {os.path.splitext(fp)[1].lower() for fp in fps_for_day}

    all_files = []
    for folder in folders:
        try:
            entries = list(os.scandir(folder))
        except FileNotFoundError:
            logger.warning("Day folder not found: %s", folder)
            continue
        for e in entries:
            if not e.is_file() or e.name.startswith("."):
                continue
            if os.path.splitext(e.name)[1].lower() not in exts:
                continue
            dt, _ = parse_datetime_from_path(e.path)
            if dt is not None and dt.strftime("%Y%m%d") != day_key:
                continue
            all_files.append(e.path)

    if not all_files:
        logger.warning("No files found in day folder(s) for %s; falling back to annotated files", day_key)
        return sorted(fps_for_day)

    # sorted so the seeded random.sample picks the same files every run
    # (os.scandir order is arbitrary)
    return sorted(all_files)

def estimate_bad_channels(valid_files, bad_dir, diag_dir, cfg):
    """
    samples up to N_SAMPLE_FILES_PER_DAY files from this group (day), scores
    every channel in 1s blocks, and flags channels that are persistently
    noisy across most of the sampled files. saves a txt list + npz summary +
    two diagnostic pngs.
    """
    logger.info("=" * 80)
    logger.info("=" * 28 + " BAD CHANNEL ESTIMATION " + "=" * 28)
    logger.info("=" * 80)

    files_by_day = defaultdict(list)

    for fp in valid_files:
        dt_file, _ = parse_datetime_from_path(fp)
        day = dt_file.strftime("%Y%m%d") if dt_file else "unknown"
        files_by_day[day].append(fp)

    bad_channels_by_group = {}

    for group_key, fps in sorted(files_by_day.items()):
        day_files = list_day_folder_files(fps, group_key)
        logger.info("%s: %d annotated files, %d files in day folder -> sampling up to %d",
                    group_key, len(fps), len(day_files),
                    cfg["bad_channel_estimation"]["n_sample_files_per_day"])
        bad_channels_by_group[group_key] = estimate_bad_channels_for_group(
            group_key, day_files, bad_dir, diag_dir, cfg)

    logger.info("All bad channel estimation complete. Saved summaries to %s", bad_dir)

    return files_by_day, bad_channels_by_group


# =============================================== #
# Feature extraction functions
# =============================================== #
def background_removal_fk(fk_db, k, f, vmin, vmax):
    """
    remove frequency-dependent background trend from already-computed fk spectrum
    (estimated from everything OUTSIDE the velocity band of interest)

    everything outside the fk filter gets subtracted rfom the whole spectrum,
    hopefully correcting for freq-dependent noise
    """

    kk, ff = np.meshgrid(k, f, indexing="ij")
    vel = np.divide(ff, kk, out=np.full_like(ff, np.nan), where=kk != 0)
    vel_abs = np.abs(vel)

    # velocity mask for the fk filter speeds (most likely using 1400-6000m/s to be very broad)
    vel_mask = (vel_abs >= vmin) & (vel_abs <= vmax)
    bg_mask = ~vel_mask

    # average background region per freq column across all wavenumbers = estimate of background nosie at each freq
    bg_spec = np.nanmean(np.where(bg_mask, fk_db, np.nan), axis=0)
    bg_trend = bg_spec - np.nanmean(bg_spec)  # centre around 0 dB
    fk_clean = fk_db - bg_trend[None, :]

    return fk_clean, vel_mask, bg_spec

def detrend_spectrum(spec_db, freq, smooth_hz):
    """
    remove a baseline from a 1D spectrum (dB), leaving behind local peaks with slighlty less
    abrupt variation - baseline is a gaussian smoothed version of the spectrum itself, following the
    general trend (with calls showing) but not the sharp noisy features peaking out
    """
    df_ = np.mean(np.diff(freq))
    sigma_bins = smooth_hz / df_ if df_ != 0 else 1.0  # Hz -> bins
    baseline = gaussian_filter1d(spec_db, sigma=sigma_bins)
    return spec_db - baseline, baseline

def compute_window_features(trace_window, dist_channels, fs, ks, cfg):
    """
    Non-uniform DFT (NUDFT) FK -- handles the channel gaps left by dropped
    bad channels, unlike a spatial FFT which needs even spacing -- -> fk in
    dB -> trim to [freq_min, freq_max] -> remove the frequency-dependent
    background trend (estimated from outside the velocity band) -> median
    spectrum inside the velocity band -> detrend.

    Time stays an ordinary FFT (sampling in time is still uniform after
    resampling); only the channel axis is transformed with a direct
    non-uniform Fourier sum, using the TRUE channel positions in
    `dist_channels` -- these may be unevenly spaced once bad channels have
    been dropped. Unlike a Lomb-Scargle periodogram (power only, no
    consistent phase across channels), the NUDFT keeps every channel's
    complex phase, so real signal still sums constructively into a sharp
    peak and pos/neg-k asymmetry (propagation direction) is preserved
    exactly, the same as the original fft2 was doing when channels were
    evenly spaced.
    """
    nt_win = trace_window.shape[1]

    # time axis: still uniformly sampled, ordinary FFT
    spec_time = np.fft.fft(trace_window, axis=1)
    freqs_full = np.fft.fftfreq(nt_win, d=1 / fs)
    freq_mask = (freqs_full >= cfg["features"]["freq_min"]) & (freqs_full <= cfg["features"]["freq_max"])
    freqs = freqs_full[freq_mask]
    spec_time = spec_time[:, freq_mask]  # (n_channels, n_freqs)

    # channel axis: irregularly spaced (bad channels dropped) -> direct
    # non-uniform DFT. E[j, c] = exp(-i * 2*pi * ks[j] * dist_channels[c]),
    # so E @ spec_time projects every surviving channel's complex spectrum
    # onto each candidate wavenumber, exactly like fft2 did when the grid
    # was regular -- just with the channels' real positions plugged in
    # instead of an assumed even spacing.
    E = np.exp(-1j * 2 * np.pi * np.outer(ks, dist_channels))   # (n_k, n_channels)
    fk_complex = E @ spec_time                                   # (n_k, n_freqs)
    fk_mag = np.abs(fk_complex)

    fk_trimmed = 10 * np.log10(fk_mag + 1e-12)

    fk_clean, vel_mask, bg_spec = background_removal_fk(fk_trimmed, ks, freqs, cfg["features"]["vel_min"], cfg["features"]["vel_max"])

    fk_before = np.where(vel_mask, fk_trimmed, np.nan)
    fk_after = np.where(vel_mask, fk_clean, np.nan)

    spec_before = np.nanmedian(fk_before, axis=0)
    spec_after = np.nanmedian(fk_after, axis=0)
    spec_detrended, baseline = detrend_spectrum(spec_after, freqs, cfg["features"]["spectral_baseline_hz"])

    return {
        "freqs": freqs,
        "freq_mask": freq_mask,
        "fk_before": fk_before,
        "fk_after": fk_after,
        "vel_mask": vel_mask,
        "bg_spec": bg_spec,
        "spec_before": spec_before,
        "spec_after": spec_after,
        "spec_detrended": spec_detrended,
        "baseline": baseline,
    }
def compute_window_features_weighted(trace_window, weights, fs, ks, cfg):
    """
    Weighted-FFT FK: same math as the original fft2 pipeline, but each
    channel is multiplied by a weight (1 = good, 0 = discard) before the
    spatial FFT. Because the channel grid stays full and regular (bad
    channels are a subset of it, not removed), the fast FFT can be used
    again instead of the NUDFT -- zero-weighting a channel drops it from
    the sum exactly the way removing it from the array would, but a lot
    cheaper for large channel counts.

    `weights` must be the same length as trace_window.shape[0] (the
    channel axis of this segment) and is expected to already reflect any
    common-mode step done upstream (see process_one_file).
    """
    nt_win = trace_window.shape[1]
    n_channels = trace_window.shape[0]

    # time axis: ordinary FFT, same as compute_window_features
    spec_time = np.fft.fft(trace_window, axis=1)
    freqs_full = np.fft.fftfreq(nt_win, d=1 / fs)
    freq_mask = (freqs_full >= cfg["features"]["freq_min"]) & (freqs_full <= cfg["features"]["freq_max"])
    freqs = freqs_full[freq_mask]
    spec_time = spec_time[:, freq_mask]  # (n_channels, n_freqs)

    # channel axis: weight each channel (0 = discard), then fast FFT.
    # Normalize by sum(weights) rather than n_channels, so windows/segments
    # with different numbers of good channels stay comparable in amplitude
    # (matches what dividing by n_channels would do if every channel were good).
    spec_weighted = spec_time * weights[:, None]
    n_good = np.sum(weights)
    norm = n_good if n_good > 0 else 1.0

    fk_complex = np.fft.fftshift(np.fft.fft(spec_weighted, axis=0), axes=0) / norm
    fk_mag = np.abs(fk_complex)

    fk_trimmed = 10 * np.log10(fk_mag + 1e-12)

    fk_clean, vel_mask, bg_spec = background_removal_fk(fk_trimmed, ks, freqs, cfg["features"]["vel_min"], cfg["features"]["vel_max"])

    fk_before = np.where(vel_mask, fk_trimmed, np.nan)
    fk_after = np.where(vel_mask, fk_clean, np.nan)

    spec_before = np.nanmedian(fk_before, axis=0)
    spec_after = np.nanmedian(fk_after, axis=0)
    spec_detrended, baseline = detrend_spectrum(spec_after, freqs, cfg["features"]["spectral_baseline_hz"])

    return {
        "freqs": freqs,
        "freq_mask": freq_mask,
        "fk_before": fk_before,
        "fk_after": fk_after,
        "vel_mask": vel_mask,
        "bg_spec": bg_spec,
        "spec_before": spec_before,
        "spec_after": spec_after,
        "spec_detrended": spec_detrended,
        "baseline": baseline,
    }


def process_one_file(args):
    import logging
    import os

    fp, tasks_by_file, run_mode, png_dir, npz_dir, bad_channels_by_group, cfg = args


    if not os.path.isfile(fp):
        return (fp, "skipped", "file not found")

    if run_mode == "list":
        annotations = tasks_by_file.get(fp, [])
        if not annotations:
            return (fp, "skipped", "no annotations for this file")
    else:
        annotations = None

    df_file, dt_tag = parse_datetime_from_path(fp)
    group_key = df_file.strftime("%Y%m%d") if df_file else "unknown"
    timestamp_file = dt_tag if dt_tag else "unknownDate_unknownTime"

    bad_idx = bad_channels_by_group.get(group_key, [])

    try:
        metadata = dw.data_handle.get_acquisition_parameters(fp, interrogator=cfg["interrogator"])
        selected_channels = [int(m // metadata["dx"]) for m in cfg["channel_range"]]
        selected_channels[2] = cfg["channel_range"][2]
        tr_full, tx, dist_full, _ = dw.data_handle.load_das_data(fp, selected_channels, metadata, interrogator=cfg["interrogator"])
    except Exception as e:
        logger.warning("Skipping file (read/metadata error): %s (%s)", fp, e)
        return (fp, "error", str(e))

    original_fs = metadata["fs"]

    # --- bad-channel handling: do this ONCE, before segmenting/resampling ---
    # bad_idx is per day/group, so it's the same for every segment and every
    # window in this file -- no reason to redo it inside the segment loop
    # (and doing it there shrinks dist_full mid-loop, which breaks slice
    # indices for later segments).
    kept_idx = np.arange(tr_full.shape[0])
    channel_weights_full = None
    if cfg["features"]["suppress_bad_channels"]:
        if cfg["features"]["suppress_mode"] == "drop":
            tr_full, dist_full, kept_idx = drop_bad_channels(tr_full, dist_full, bad_idx)
        elif cfg["features"]["suppress_mode"] == "weight":
            # keep the full, regular channel grid -- just carry a 0/1 weight
            # vector alongside it through resampling/segmenting, so the fast
            # FFT can still be used on the channel axis.
            channel_weights_full = build_channel_weights(
                tr_full.shape[0], bad_idx,
                taper_channels=cfg["features"].get("gap_taper_channels", 3),
            )        
        else:
            tr_full = suppress_bad_channels(tr_full, bad_idx, mode=cfg["features"]["suppress_mode"])

         
    dx = float(metadata["dx"])
    duration_s = tr_full.shape[1] / original_fs

    # --- segments: always 4-tuples (slice, seg_tuple, label, ann_spec) ---
    if run_mode == "list":
        seg_defs = segments_from_annotations(
            dist_full, annotations, cfg["features"]["segment_length_m"],
            cfg["channel_range"][2], cfg["features"]["min_channels_per_segment"])
    else:
        seg_defs = [(*s, None) for s in build_segments_from_dist(
            dist_full, cfg["channel_range"], cfg["features"]["segment_length_m"],
            min_channels=cfg["features"]["min_channels_per_segment"])]

    if not seg_defs:
        return (fp, "skipped", "no valid segments found")

    # --- group annotations by window (list mode only) ---
    if run_mode == "list":
        ann_by_window = defaultdict(list)
        n_no_widx = 0
        for a in annotations:
            widx_a = a.get("window_index")
            if widx_a is None:
                n_no_widx += 1
                continue
            ann_by_window[int(widx_a)].append(a)
        if n_no_widx:
            logger.warning("%s: %d annotations have no window_index and will be ignored", fp, n_no_widx)
        if not ann_by_window:
            return (fp, "skipped", "no annotations with a window_index")
    else:
        ann_by_window = {}

    # --- resample + windowing params ---
    trace_full, tx, fs = resample_trace_to_target_fs(tr_full, tx, original_fs, cfg["features"]["target_fs"])

    _, nt = trace_full.shape
    win_samples = int(round(cfg["features"]["window_length_s"] * fs))
    hop_samples = int(win_samples * (1 - cfg["features"]["window_overlap"]))

    if win_samples <= 1 or hop_samples <= 0:
        return (fp, "skipped", "invalid windowing parameters")

    saved_count = 0

    weighted_mode = (
        cfg["features"]["suppress_bad_channels"]
        and cfg["features"]["suppress_mode"] == "weight"
    )

    for slc, seg_tuple, seg_label, ann_spec in seg_defs:
        trace_seg_full = trace_full[slc, :]
        dist_seg = dist_full[slc]
        n_channels = trace_seg_full.shape[0]

        weights_seg = channel_weights_full[slc] if weighted_mode else None
        n_good_seg = int(np.sum(weights_seg > 0)) if weighted_mode else n_channels

        if n_channels < cfg["features"]["min_channels_per_segment"]:
            return (fp, "skipped", f"segment {seg_label} has too few channels")
        if weighted_mode and n_good_seg < cfg["features"]["min_channels_per_segment"]:
            return (fp, "skipped", f"segment {seg_label} has too few GOOD channels ({n_good_seg})")

        dx_eff = selected_channels[2] * dx

        if weighted_mode:
            # full, regular channel count in this segment -> the wavenumber
            # grid a plain FFT naturally produces (fftshifted to run low-to-high).
            ks = np.fft.fftshift(np.fft.fftfreq(n_channels, d=dx_eff))
        else:
            # "drop" mode (and zero/interp) keep the fixed-resolution grid:
            # under "drop" n_channels varies segment to segment/file to file,
            # so a fixed linspace grid keeps fk arrays a consistent shape.
            k_nyq = 1.0 / (2 * dx_eff)
            ks = np.linspace(-k_nyq, k_nyq, cfg["features"]["wavenumber_bins"])

        # common-mode removal + channel-mean removal + bandpass, applied to the
        # FULL segment trace (all time samples) BEFORE slicing into windows --
        # gives sosfiltfilt enough context to settle cleanly, so every window
        # (including the last) sees artifact-free samples at its edges.
        if cfg["features"]["remove_common_mode"]:
            if weighted_mode:
                # weighted mean over GOOD channels only -- averaging over all
                # channels (including zero-weighted ones) would smuggle
                # nonzero values back into channels we're trying to discard.
                good_mask = weights_seg > 0
                common_mode = np.mean(trace_seg_full[good_mask, :], axis=0, keepdims=True)
                trace_seg_full = trace_seg_full - common_mode
                trace_seg_full[~good_mask, :] = 0.0  # keep bad channels at exactly 0
            else:
                trace_seg_full = trace_seg_full - np.mean(trace_seg_full, axis=0, keepdims=True)
        if cfg["features"]["remove_channel_mean"]:
            trace_seg_full = trace_seg_full - np.mean(trace_seg_full, axis=1, keepdims=True)
        if cfg["features"]["apply_bandpass"]:
            sos_bpfilter = dw.dsp.butterworth_filter(
                [cfg["features"]["bandpass_order"],
                    [cfg["features"]["freq_min"], cfg["features"]["freq_max"]], 'bp'], fs)
            trace_seg_full = sp.sosfiltfilt(sos_bpfilter, trace_seg_full, axis=1)

        for w_start, w_end, widx in sliding_windows(nt, win_samples, hop_samples):

            if run_mode == "list":
                ann_this_window = ann_by_window.get(widx, [])
                if not ann_this_window:
                    continue

                anns_matching_segment = [a for a in ann_this_window if a["fiber_segment"] == ann_spec]
                if not anns_matching_segment:
                    continue

            else:
                # folder mode: one unlabeled "pseudo-annotation" per window so the
                # save loop below stays identical to list mode
                anns_matching_segment = [{
                    "CallType": "unknown",
                    "fiber_segment": seg_label,
                    "segment_start_seconds": None,
                    "segment_start_realtime": "",
                    "timestamp": "",
                    "original_file_path": fp,
                    "npz_path": "",
                    "source_list_file": "",
                }]
            trace_window = trace_seg_full[:, w_start:w_end].astype(np.float32)
            time_window = np.arange(w_start, w_end) / fs

            if weighted_mode:
                feats = compute_window_features_weighted(trace_window, weights_seg, fs, ks, cfg)
            else:
                feats = compute_window_features(trace_window, dist_seg, fs, ks, cfg)
                
            for ann_i, ann in enumerate(anns_matching_segment):
                calltype = ann.get("CallType", "unknown")
                fiber_segment = ann.get("fiber_segment", "")
                seg_start_seconds = ann.get("segment_start_seconds", None)
                seg_start_realtime = ann.get("segment_start_realtime", "")
                timestamp_ann = ann.get("timestamp", "") or timestamp_file

                tag_raw = (
                    f"{timestamp_ann}"
                    f"__CT-{calltype}"
                    f"__FS-{fiber_segment}"
                    f"__SEG-{seg_label}"
                    f"__W-{widx:04d}"
                    f"__A-{ann_i:02d}"
                )
                tag = sanitize_filename(tag_raw)
                """save the PNG diagnostics (optional) + the NPZ feature file for one window/annotation."""


                if cfg["features"]["save_pngs"]:
                    plot_fk_before_after(
                        feats["fk_before"], feats["fk_after"], feats["freqs"], ks,
                        calltype, seg_label, widx, png_dir, tag,
                    )
                    plot_spectrum_detrended(
                        feats["freqs"], feats["spec_before"], feats["baseline"],
                        feats["spec_detrended"], calltype, seg_label, widx, png_dir, tag,
                    )

                np.savez_compressed(
                    os.path.join(npz_dir, f"{tag}_fk_processed.npz"),
                    fk_db_before=feats["fk_before"].astype(np.float32),
                    fk_db_after=feats["fk_after"].astype(np.float32),
                    freqs=feats["freqs"].astype(np.float32),
                    ks=ks.astype(np.float32),
                    time_axis=time_window.astype(np.float32),
                    freq_mask=feats["freq_mask"],
                    velocity_mask=feats["vel_mask"],
                    spectrum_before=feats["spec_before"].astype(np.float32),
                    spectrum_after=feats["spec_after"].astype(np.float32),
                    spectrum_after_detrended=feats["spec_detrended"].astype(np.float32),
                    spectrum_baseline=feats["baseline"].astype(np.float32),
                    background_spectrum=feats["bg_spec"].astype(np.float32),
                    fs=float(fs),
                    original_fs=float(original_fs),
                    target_fs=float(cfg["features"]["target_fs"]),
                    nt=time_window.shape[0],
                    duration_s=float(duration_s),
                    dx=dx,
                    channel_indices=selected_channels,
                    n_channels=n_channels,
                    bad_channel_indices=np.asarray(bad_idx, dtype=np.int32),
                    day_key=str(group_key),
                    group_key=str(group_key),
                    file_path=fp,
                    original_file_path=str(ann.get("original_file_path", fp)),
                    source_npz_path=str(ann.get("npz_path", "")),
                    source_list_file=str(ann.get("source_list_file", "")),
                    timestamp=str(timestamp_ann),
                    CallType=str(calltype),
                    species=str(calltype),  # kept for compatibility
                    fiber_segment=str(fiber_segment),
                    requested_fiber_segment=str(fiber_segment),
                    channel_range=cfg["channel_range"],
                    freq_range=[cfg["features"]["freq_min"], cfg["features"]["freq_max"]],
                    velocity_range=[cfg["features"]["vel_min"], cfg["features"]["vel_max"]],
                    window_index=int(widx),
                    window_start_s=float(w_start / fs),
                    window_end_s=float(w_end / fs),
                    window_length_s=float(cfg["features"]["window_length_s"]),
                    window_overlap=float(cfg["features"]["window_overlap"]),
                    segment_label=str(seg_label),
                    segment_m=np.array(seg_tuple, dtype=np.int64),
                    segment_length_m=int(cfg["features"]["segment_length_m"]),
                    dist_segment=dist_seg.astype(np.float32),
                    annotation_segment_start_seconds=np.nan if seg_start_seconds is None else float(seg_start_seconds),
                    annotation_segment_start_realtime=str(seg_start_realtime),
                )


                saved_count += 1

    if saved_count == 0:
        return (fp, "skipped", "no matching segment/window")
    else:
        return (fp, "ok", f"Saved {saved_count} windows")


def feature_extract(valid_files, tasks_by_file, run_mode, png_dir, npz_dir, bad_channels_by_group, cfg):

    args = [
        (fp, tasks_by_file, run_mode, png_dir, npz_dir, bad_channels_by_group, cfg)
        for fp in valid_files
        if not file_already_processed(fp, npz_dir)
    ]
    n_skipped = len(valid_files) - len(args)
    if n_skipped:
        logger.info("Skipping %d files already processed (NPZs found in %s)", n_skipped, npz_dir)

    logger.info("=" * 80)
    logger.info("=" * 30 + " FEATURE EXTRACTION " + "=" * 30)
    logger.info("=" * 80)
    logger.info("Starting feature extraction for %d files with %d workers", len(args), cfg["n_workers"])

    with Pool(processes=cfg["n_workers"]) as pool:
        results = list(
            tqdm(pool.imap(process_one_file, args, chunksize=1), total=len(args), desc="Feature extraction", unit="file")
        )

    logger.info("Feature extraction complete. Saved NPZ files to %s", npz_dir)

    return results