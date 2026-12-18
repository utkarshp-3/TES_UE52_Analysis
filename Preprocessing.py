#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TES RIXS batch processor  (step scans + fly scans)

Created on Wed Jun  3 08:50:46 2026
@author: utkarshprakash

Fly-scan support added Dec 2026.

Two scan types are handled:

  STEP scan (old)  : <stem>.npz  +  <stem>_data/<...>_beamline_data.npz
                     Each scan point is a fixed energy; TES events are assigned
                     to the point whose [start, end] window contains them.
                     -> processed exactly as before.

  FLY scan (new)   : <stem>.npz
                     <stem>_metadata.json                      ("scantype": "flyscan")
                     <stem>_beamline_data.npz                  (per-point summary)
                     <stem>_beamline_data_sgm_en_raw.npz       (continuous energy readback)
                     <stem>_beamline_data_i0_raw.npz           (raw i0 events)
                     <stem>_beamline_data_tey_raw.npz          (raw tey events)
                     The mono sweeps continuously, so each TES event gets its own
                     incident energy by interpolating the raw sgm_en readback at the
                     event time. Events are then binned on a regular Ein grid, and
                     the time spent in each bin (dwell) plus the mean i0 / tey per bin
                     are saved so the plane can be normalised.

The beamline files may sit either in the <stem>_data/ sub-folder (old layout)
or directly next to the TES file - both are searched.
"""

import os
import re
import json
import shutil
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# USER SETTINGS
# ============================================================

RAW_DATA_DIR = '/Users/utkarshprakash/Documents/Phd/Projects/JPH-Mn/MnBPY/L2/RawData'

OUTPUT_DIR = '/Users/utkarshprakash/Documents/Phd/Projects/JPH-Mn/MnBPY/L2/Processed'

# ============================================================
# RIXS SETTINGS
# ============================================================

EMISSION_MIN = 200.0
EMISSION_MAX = 1000.0
EMISSION_BIN = 0.1

MIN_COUNTS_PER_CHANNEL = 50

# ------------------------------------------------------------
# SCAN MODE
#   "auto" : detect from metadata json / presence of *_sgm_en_raw.npz
#   "step" : force old step-scan processing
#   "fly"  : force fly-scan processing
# ------------------------------------------------------------

SCAN_MODE = "auto"

# ------------------------------------------------------------
# FLY-SCAN SETTINGS
# ------------------------------------------------------------

# Incident-energy bin width (eV). None = use the spacing of the
# nominal points written by the beamline (sgm_en_point), else 0.1 eV.
FLY_EIN_BIN = None

# Time resolution (s) used to compute the dwell time per Ein bin.
FLY_DWELL_DT = 1e-3

# Keithley readings above this are overflow / "no reading" (9.9e37).
INVALID_READING = 1e30

# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOGGING
# ============================================================

LOGFILE = os.path.join(OUTPUT_DIR, "processing_log.txt")

with open(LOGFILE, "w") as f:
    f.write("TES RIXS PROCESSING LOG\n")
    f.write("=" * 80 + "\n\n")


def log(message):
    print(message)
    with open(LOGFILE, "a") as f:
        f.write(message + "\n")


# ============================================================
# PARSE SCANS
# ============================================================

def is_tes_file(fname):
    """TES event file: <...>scan_<N>.npz, not a beamline file."""
    return fname.endswith(".npz") and "beamline" not in fname


def parse_scans(scan_text):

    scan_text = scan_text.strip().lower()

    # ALL SCANS
    if scan_text == "all":
        scans = []
        for fname in os.listdir(RAW_DATA_DIR):
            if is_tes_file(fname):
                m = re.search(r"scan_(\d+)", fname, re.IGNORECASE)
                if m:
                    scans.append(int(m.group(1)))
        return sorted(set(scans))

    # RANGE
    if "-" in scan_text:
        start, stop = map(int, scan_text.split("-"))
        return list(range(start, stop + 1))

    # LIST
    return [int(x.strip()) for x in scan_text.split(",") if x.strip()]


# ============================================================
# FIND FILES
# ============================================================

def find_scan_files(scan_number):
    """
    Returns a dict:
        tes       : TES event file
        beamline  : combined *_beamline_data.npz (or None)
        raw       : {signal_name: path} for *_beamline_data_<name>_raw.npz
        metadata  : *_metadata.json (or None)
    """

    files = {"tes": None, "beamline": None, "raw": {}, "metadata": None}

    # 'scan_758' must not match 'scan_7582'
    tag = re.compile(rf"scan_{scan_number}(?!\d)", re.IGNORECASE)

    for fname in sorted(os.listdir(RAW_DATA_DIR)):
        if is_tes_file(fname) and tag.search(Path(fname).stem):
            files["tes"] = os.path.join(RAW_DATA_DIR, fname)
            break

    if files["tes"] is None:
        return files

    stem = Path(files["tes"]).stem

    # Old layout: <stem>_data/ ; new layout: same folder as TES file
    search_dirs = [os.path.join(RAW_DATA_DIR, stem + "_data"), RAW_DATA_DIR]

    for d in search_dirs:

        if not os.path.isdir(d):
            continue

        in_data_dir = (d != RAW_DATA_DIR)

        for fname in sorted(os.listdir(d)):

            # In the flat raw folder only accept files of this scan
            if not in_data_dir and not fname.startswith(stem):
                continue

            path = os.path.join(d, fname)

            if files["beamline"] is None and fname.endswith("_beamline_data.npz"):
                files["beamline"] = path

            m = re.search(r"_beamline_data_(.+)_raw\.npz$", fname)
            if m and m.group(1) not in files["raw"]:
                files["raw"][m.group(1)] = path

            if files["metadata"] is None and fname.endswith("_metadata.json"):
                files["metadata"] = path

    return files


def detect_mode(files):

    if SCAN_MODE in ("step", "fly"):
        return SCAN_MODE, f"forced by SCAN_MODE = '{SCAN_MODE}'"

    if files["metadata"] is not None:
        try:
            with open(files["metadata"]) as f:
                meta = json.load(f)
            st = str(meta.get("scantype", "")).lower()
            plan = str(meta.get("plan_name", "")).lower()
            if "fly" in st or "fly" in plan:
                return "fly", f"metadata (scantype='{st}', plan='{plan}')"
            if st or plan:
                return "step", f"metadata (scantype='{st}', plan='{plan}')"
        except Exception as e:
            log(f"WARNING: could not read metadata: {e}")

    if "sgm_en" in files["raw"]:
        return "fly", "found *_sgm_en_raw.npz"

    return "step", "no fly-scan files found"


# ============================================================
# LOAD TES (shared)
# ============================================================

def load_tes(tes_file):

    log("")
    log("Loading TES data...")

    tes = np.load(tes_file)

    timestamps = tes["timestamps"]
    energies = tes["energies"]
    channels = tes["channels"]

    log(f"TES events: {len(energies):,}")

    event_time = timestamps / 1e9

    unique_ch, ch_counts = np.unique(channels, return_counts=True)
    good_channels = unique_ch[ch_counts >= MIN_COUNTS_PER_CHANNEL]
    channel_mask = np.isin(channels, good_channels)

    log(f"Using {len(good_channels)} channels")

    return event_time[channel_mask], energies[channel_mask]


def emission_edges():
    return np.arange(EMISSION_MIN, EMISSION_MAX + EMISSION_BIN, EMISSION_BIN)


# ============================================================
# STEP SCAN  (unchanged logic)
# ============================================================

def build_step_plane(event_time, energies, beam):

    incident_energy = beam["sgm_en"]
    scan_start = beam["tes_scan_point_start"]
    scan_end = beam["tes_scan_point_end"]

    log(f"Scan points: {len(incident_energy)}")

    log("")
    log("Matching TES events...")

    idx = np.searchsorted(scan_start, event_time, side="right") - 1
    valid = (idx >= 0) & (idx < len(scan_start))
    idx_valid = idx[valid]
    inside_window = event_time[valid] <= scan_end[idx_valid]
    valid_indices = np.where(valid)[0][inside_window]

    idx = idx[valid_indices]
    event_eout = energies[valid_indices]
    event_ein = incident_energy[idx]

    log(f"Matched events: {len(event_eout):,}")

    log("")
    log("Building RIXS plane...")

    eout_edges = emission_edges()

    if len(incident_energy) > 1:
        dE = np.median(np.diff(incident_energy))
    else:
        dE = 0.1

    ein_edges = np.concatenate(
        [incident_energy - dE / 2, [incident_energy[-1] + dE / 2]]
    )

    rixs_plane, _, _ = np.histogram2d(
        event_ein, event_eout, bins=[ein_edges, eout_edges]
    )

    return incident_energy, ein_edges, eout_edges, rixs_plane, {}


# ============================================================
# FLY SCAN
# ============================================================

def load_raw_signal(path, name):
    """Return (time, value) from a *_raw.npz file, sorted by time."""

    d = np.load(path)

    if name in d.files:
        vkey = name
    else:
        vkey = [k for k in d.files if "time" not in k][0]

    tkey = [k for k in d.files if "time" in k][0]

    t = np.asarray(d[tkey], dtype=float)
    v = np.asarray(d[vkey], dtype=float)

    order = np.argsort(t, kind="stable")
    return t[order], v[order]


def energy_track(files, beam):
    """
    Time -> incident energy lookup for the sweep.

    The raw sgm_en monitor re-posts the same value several times; only
    the first occurrence of each new value is a real update, so repeated
    values are dropped before interpolation.
    """

    if "sgm_en" in files["raw"]:
        t, e = load_raw_signal(files["raw"]["sgm_en"], "sgm_en")
        source = "raw sgm_en readback"
    else:
        tkey = "timestamp_event" if "timestamp_event" in beam.files else "tes_scan_point_start"
        t = np.asarray(beam[tkey], dtype=float)
        e = np.asarray(beam["sgm_en"], dtype=float)
        source = f"per-point sgm_en vs {tkey} (raw file missing)"

    keep = np.r_[True, np.diff(e) != 0]
    t, e = t[keep], e[keep]

    # strictly increasing time for np.interp
    t, first = np.unique(t, return_index=True)
    e = e[first]

    return t, e, source


def build_fly_plane(event_time, energies, beam, files):

    scan_start = beam["tes_scan_point_start"]
    scan_end = beam["tes_scan_point_end"]

    t0, t1 = scan_start[0], scan_end[-1]

    log(f"Scan points (beamline summary): {len(scan_start)}")
    log(f"Sweep duration: {t1 - t0:.2f} s")

    # --------------------------------------------------------
    # Energy vs time
    # --------------------------------------------------------

    tr, er, source = energy_track(files, beam)

    log(f"Energy track from {source}: {len(tr)} updates, "
        f"{er.min():.3f} -> {er.max():.3f} eV")

    if (t1 - t0) > 0 and len(tr) > 1:
        vel = (np.interp(t1, tr, er) - np.interp(t0, tr, er)) / (t1 - t0)
        log(f"Mean sweep velocity: {vel:.4f} eV/s")

    # --------------------------------------------------------
    # Ein grid
    # --------------------------------------------------------

    if FLY_EIN_BIN is not None:
        dE = float(FLY_EIN_BIN)
    elif "sgm_en_point" in beam.files and len(beam["sgm_en_point"]) > 1:
        dE = float(np.round(np.median(np.diff(beam["sgm_en_point"])), 6))
    else:
        dE = 0.1

    # fine time grid -> energy, used for both grid range and dwell
    tg = np.arange(t0, t1, FLY_DWELL_DT)
    eg = np.interp(tg, tr, er)

    i_lo = int(np.round(eg.min() / dE))
    i_hi = int(np.round(eg.max() / dE))
    ein_centers = np.arange(i_lo, i_hi + 1) * dE
    ein_edges = np.r_[ein_centers - dE / 2, ein_centers[-1] + dE / 2]

    log(f"Ein grid: {ein_centers[0]:.3f} -> {ein_centers[-1]:.3f} eV, "
        f"{len(ein_centers)} bins of {dE:g} eV")

    # --------------------------------------------------------
    # Dwell per bin
    # --------------------------------------------------------

    samples_per_bin, _ = np.histogram(eg, bins=ein_edges)
    dwell = samples_per_bin * FLY_DWELL_DT

    log(f"Dwell per bin: median {np.median(dwell):.3f} s, "
        f"min {dwell.min():.3f} s, max {dwell.max():.3f} s")

    if dwell.max() > 3 * np.median(dwell):
        log("  NOTE: large dwell in edge bins = mono sitting still before/after "
            "the sweep. Use counts / dwell_time when comparing bins.")

    # --------------------------------------------------------
    # Per-bin i0 / tey (time-weighted mean of raw readings)
    # --------------------------------------------------------

    extras = {"dwell_time": dwell}

    for name, path in files["raw"].items():

        if name == "sgm_en":
            continue

        try:
            ts, vs = load_raw_signal(path, name)
        except Exception as e:
            log(f"WARNING: could not read {name} raw file: {e}")
            continue

        good = np.isfinite(vs) & (np.abs(vs) < INVALID_READING)
        n_bad = int((~good).sum())

        if good.sum() < 2:
            log(f"{name}: not enough valid readings, skipped")
            continue

        vg = np.interp(tg, ts[good], vs[good])
        s, _ = np.histogram(eg, bins=ein_edges, weights=vg)

        with np.errstate(invalid="ignore", divide="ignore"):
            per_bin = s / samples_per_bin

        extras[name] = per_bin

        log(f"{name}: {good.sum()} valid / {len(vs)} readings "
            f"({n_bad} overflow/invalid dropped)")

    # --------------------------------------------------------
    # Assign energies to events
    # --------------------------------------------------------

    log("")
    log("Matching TES events...")

    in_scan = (event_time >= t0) & (event_time <= t1)

    event_ein = np.interp(event_time[in_scan], tr, er)
    event_eout = energies[in_scan]

    log(f"Matched events: {len(event_eout):,} "
        f"({(~in_scan).sum():,} outside sweep window dropped)")

    # --------------------------------------------------------
    # RIXS plane
    # --------------------------------------------------------

    log("")
    log("Building RIXS plane...")

    eout_edges = emission_edges()

    rixs_plane, _, _ = np.histogram2d(
        event_ein, event_eout, bins=[ein_edges, eout_edges]
    )

    return ein_centers, ein_edges, eout_edges, rixs_plane, extras


# ============================================================
# PROCESS SCAN
# ============================================================

def process_scan(scan_number):

    log("")
    log("=" * 80)
    log(f"PROCESSING SCAN {scan_number}")
    log("=" * 80)

    files = find_scan_files(scan_number)

    if files["tes"] is None:
        raise FileNotFoundError(f"TES file not found for scan {scan_number}")

    if files["beamline"] is None:
        raise FileNotFoundError(f"Beamline file not found for scan {scan_number}")

    mode, why = detect_mode(files)

    log(f"SCAN MODE: {mode.upper()}  ({why})")
    log("")
    log(f"TES FILE:\n{files['tes']}")
    log("")
    log(f"BEAMLINE FILE:\n{files['beamline']}")

    if files["raw"]:
        log("")
        log("RAW BEAMLINE FILES:")
        for name, path in files["raw"].items():
            log(f"  {name}: {path}")

    if files["metadata"]:
        log("")
        log(f"METADATA:\n{files['metadata']}")

    event_time, energies = load_tes(files["tes"])

    log("")
    log("Loading beamline data...")

    beam = np.load(files["beamline"])

    if mode == "fly":
        incident_energy, ein_edges, eout_edges, rixs_plane, extras = (
            build_fly_plane(event_time, energies, beam, files)
        )
    else:
        incident_energy, ein_edges, eout_edges, rixs_plane, extras = (
            build_step_plane(event_time, energies, beam)
        )

    # ========================================================
    # SAVE RIXS
    # ========================================================

    rixs_file = os.path.join(OUTPUT_DIR, f"scan{scan_number}.npz")

    # 2D grids exactly like old format
    mono_grid, emission_grid = np.meshgrid(incident_energy, eout_edges[:-1])

    # Fly scans additionally store 1D arrays along mono:
    #   dwell_time (s), i0, tey   -> e.g. counts / dwell_time / i0
    np.savez(
        rixs_file,
        mono=mono_grid,
        emission=emission_grid,
        counts=rixs_plane.T,
        **extras,
    )

    # ========================================================
    # SAVE BEAMLINE
    # ========================================================

    beamline_out = os.path.join(OUTPUT_DIR, f"scan{scan_number}_bld.npz")
    shutil.copy2(files["beamline"], beamline_out)

    outputs = [rixs_file, beamline_out]

    for name, path in files["raw"].items():
        out = os.path.join(OUTPUT_DIR, f"scan{scan_number}_bld_{name}_raw.npz")
        shutil.copy2(path, out)
        outputs.append(out)

    if files["metadata"]:
        out = os.path.join(OUTPUT_DIR, f"scan{scan_number}_metadata.json")
        shutil.copy2(files["metadata"], out)
        outputs.append(out)

    # ========================================================
    # SAVE FIGURE
    # ========================================================

    png_file = os.path.join(OUTPUT_DIR, f"scan{scan_number}.png")

    if mode == "fly":
        # counts per second, so edge bins with long dwell don't dominate
        with np.errstate(invalid="ignore", divide="ignore"):
            image = rixs_plane / extras["dwell_time"][:, None]
        image[~np.isfinite(image)] = 0
        cbar_label = "Counts / s"
    else:
        image = rixs_plane
        cbar_label = "Counts"

    plt.figure(figsize=(8, 6))

    extent = [ein_edges[0], ein_edges[-1], eout_edges[0], eout_edges[-1]]

    plt.imshow(
        image.T,
        origin="lower",
        aspect="auto",
        extent=extent,
        interpolation="nearest",
    )

    plt.xlabel("Incident Energy (eV)")
    plt.ylabel("Emission Energy (eV)")
    plt.title(f"Scan {scan_number} ({mode} scan)")
    plt.colorbar(label=cbar_label)
    plt.tight_layout()
    plt.savefig(png_file, dpi=300)
    plt.close()

    outputs.append(png_file)

    # ========================================================
    # VERIFY FILES
    # ========================================================

    log("")
    log("Verifying outputs...")

    for outfile in outputs:
        if os.path.exists(outfile):
            size_mb = os.path.getsize(outfile) / 1024**2
            log(f"✓ SAVED: {outfile}")
            log(f"  Size: {size_mb:.2f} MB")
        else:
            raise RuntimeError(f"Output missing:\n{outfile}")

    log("")
    log(f"SCAN {scan_number} COMPLETE")

    return mode


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 80)
    print("TES RIXS BATCH PROCESSOR")
    print("=" * 80)

    scan_text = input(
        "\nEnter scans (1312-1316, 1312,1314,1315, or all):\n\n"
    )

    SCANS = parse_scans(scan_text)

    log("")
    log("=" * 80)
    log("RUN STARTED")
    log("=" * 80)
    log(f"RAW DATA DIRECTORY:\n{RAW_DATA_DIR}")
    log("")
    log(f"OUTPUT DIRECTORY:\n{OUTPUT_DIR}")
    log("")
    log(f"SCAN MODE SETTING: {SCAN_MODE}")
    log("")
    log(f"SCANS TO PROCESS:\n{SCANS}")

    success = 0
    failed = 0
    modes = {}

    for scan in SCANS:
        try:
            mode = process_scan(scan)
            modes[scan] = mode
            success += 1
        except Exception as e:
            failed += 1
            log("")
            log(f"FAILED SCAN {scan}")
            log(str(e))
            log("")

    # ========================================================
    # SUMMARY
    # ========================================================

    log("")
    log("=" * 80)
    log("SUMMARY")
    log("=" * 80)
    log(f"Successful scans : {success}")
    log(f"  step scans     : {sum(m == 'step' for m in modes.values())}")
    log(f"  fly scans      : {sum(m == 'fly' for m in modes.values())}")
    log(f"Failed scans     : {failed}")
    log("")
    log(f"Output folder:\n{OUTPUT_DIR}")
    log("")
    log(f"Log file:\n{LOGFILE}")

    print("\nFinished.")
