"""Shared loading, alignment and conditioning for the cc233 replication.

Two things here are load-bearing and worth reading before trusting any result:

* `volume_triggers` / `align_offset` — the EEG has 2625 volume triggers but the image
  series has 2623 volumes. Which end the two spares belong to shifts everything by 6 s.
  `align_offset` settles it with head motion, independently of the hypothesis under test.

* `condition_phase` — referencing each voxel to its whole-run complex mean does NOT work:
  ~5 rad of drift over a two-hour run collapses that mean toward zero and leaves a phase
  SD near that of uniform random phase. Unwrap over time and high-pass instead.
"""
import datetime as dt
import glob
import gzip
import os
import re
import shutil
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sg
from scipy.ndimage import uniform_filter1d

DATA = Path(os.environ.get("CC233_DATA", "data")) / "ds005127"
WORK = Path(os.environ.get("CC233_WORK", "work"))
SUB, SES, ACQ = "sub-00078", "ses-2", "20170309T0153"

TR = 3.0
TE = 0.036
GAMMA = 2.675e8          # rad / s / T
HIGHPASS_VOLUMES = 21    # 63 s moving-average high-pass
FRONTAL = ["Fp1", "Fp2", "Fpz", "F3", "F4", "F7", "F8", "Fz"]
SLOW_WAVE_BAND = (0.5, 4.0)


# ---------------------------------------------------------------- imaging

def nifti_header(path):
    with gzip.open(path, "rb") as fh:
        h = fh.read(352)
    assert struct.unpack("<i", h[0:4])[0] == 348, "not a NIfTI-1 file"
    dim = struct.unpack("<8h", h[40:56])
    return {
        "dim": dim[1:5],
        "datatype": struct.unpack("<h", h[70:72])[0],
        "slice_start": struct.unpack("<h", h[74:76])[0],
        "pixdim": struct.unpack("<8f", h[76:108])[1:5],
        "vox_offset": int(struct.unpack("<f", h[108:112])[0]),
        "slice_end": struct.unpack("<h", h[120:122])[0],
        "slice_code": struct.unpack("<B", h[122:123])[0],
        "slice_duration": float(struct.unpack("<f", h[132:136])[0]),
        "srow": np.array([struct.unpack("<4f", h[280 + 16 * i:296 + 16 * i]) for i in range(3)]),
    }


def decompress_bold(nii_gz, raw_path):
    """Decompress once to a raw file so the series can be memory-mapped.

    The decompressed complex series is ~7.25 GB, past the RAM of a modest machine, so it
    is never loaded whole; everything downstream works slice by slice.
    """
    hdr = nifti_header(nii_gz)
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(nii_gz, "rb") as fi, open(raw_path, "wb") as fo:
            fi.read(hdr["vox_offset"])
            shutil.copyfileobj(fi, fo, length=64 << 20)
    nx, ny, nz, nt = hdr["dim"]
    arr = np.memmap(raw_path, dtype="complex64", mode="r", shape=(nt, nz, ny, nx))
    return arr, hdr


def brain_mask(vol, n_probe=40, frac=0.25):
    nt = vol.shape[0]
    acc = np.zeros(vol.shape[1:], np.float64)
    for t in np.linspace(0, nt - 1, n_probe).astype(int):
        acc += np.abs(vol[t])
    acc /= n_probe
    return acc > frac * np.percentile(acc, 99.5)


# ---------------------------------------------------------------- EEG

def load_eeg():
    vhdr = glob.glob(str(DATA / "derivatives/eeg_gac_cbc" / "**" / f"*{ACQ}_eeg.vhdr"),
                     recursive=True)[0]
    base = vhdr[:-5]
    text = Path(vhdr).read_text(errors="replace")
    sr = 1e6 / float(re.search(r"SamplingInterval=([\d.]+)", text).group(1))
    nch = int(re.search(r"NumberOfChannels=(\d+)", text).group(1))
    npt = int(re.search(r"DataPoints=(\d+)", text).group(1))
    names = [l.split("=")[1].split(",")[0] for l in text.splitlines() if re.match(r"Ch\d+=", l)]
    assert "VECTORIZED" in text, "expected channel-major BrainVision data"
    dat = (glob.glob(base + "*.dat") + glob.glob(base + "*.eeg"))[0]
    data = np.memmap(dat, dtype="<f4", mode="r", shape=(nch, npt))
    return data, names, sr, Path(base + ".vmrk").read_text(errors="replace")


def volume_triggers(vmrk, n_volumes=None):
    """R128 markers are the scanner's per-volume triggers (median interval == TR).

    Pass `n_volumes=None` to return all triggers so `align_offset` can score non-zero
    offsets before truncating at the chosen alignment.
    """
    pos = np.array([int(l.split("=")[1].split(",")[2]) for l in vmrk.splitlines()
                    if l.startswith("Mk") and l.split("=")[1].split(",")[1] == "R128"])
    if n_volumes is None:
        return pos, len(pos)
    return pos[:n_volumes], len(pos)


def recording_start(vmrk):
    ts = re.search(r"New Segment,,\d+,\d+,\d+,(\d{20})", vmrk).group(1)
    return (dt.datetime.strptime(ts[:14], "%Y%m%d%H%M%S")
            + dt.timedelta(microseconds=int(ts[14:])))


def slow_wave_trace(eeg, names, sr):
    idx = [names.index(c) for c in FRONTAL if c in names]
    sos = sg.butter(4, SLOW_WAVE_BAND, btype="band", fs=sr, output="sos")
    return sg.sosfiltfilt(sos, np.asarray(eeg[idx, :], dtype=np.float64), axis=1).mean(axis=0)


# ---------------------------------------------------------------- alignment

def align_offset(motion, eeg, triggers, sr, max_offset=4):
    """Settle EEG-to-image alignment with head motion, not with slow waves.

    The hypothesis under test concerns slow waves, so aligning on slow waves would be
    circular. Movement appears in both the fMRI motion parameters and the EEG, and is
    independent of it.
    """
    fd = np.concatenate([[0.0], np.abs(np.diff(motion, axis=0)).sum(axis=1)])
    sos = sg.butter(4, [1.0, 15.0], btype="band", fs=sr, output="sos")
    amp = np.abs(sg.sosfiltfilt(sos, np.asarray(eeg[:62, :], np.float32), axis=1)).mean(axis=0)
    width = int(round(TR * sr))
    index = np.array([amp[p:p + width].std() for p in triggers])
    scores = {}
    for off in range(0, max_offset + 1):
        if off + len(fd) > len(index):
            continue
        scores[off] = float(np.corrcoef(fd, index[off:off + len(fd)])[0, 1])
    best = max(scores, key=scores.get)
    return best, scores


# ---------------------------------------------------------------- staging

STAGE_CODES = {2: "N3", 3: "N2", 6: "Wake"}   # 4 == N1, or REM when the REM column is 1


def sleep_stages(start, triggers, sr, n_volumes):
    path = glob.glob(str(DATA / "derivatives/sleep_scoring_mr" / "**" / f"*{ACQ}.txt"),
                     recursive=True)[0]
    sc = pd.read_csv(path, sep="\t")
    sc.columns = [c.strip() for c in sc.columns]

    def stage(row):
        s, rem = row["Score"], row["REM"]
        if s in STAGE_CODES:
            return STAGE_CODES[s]
        if s == 4:
            return "REM" if rem == 1 else "N1"
        return "undef"

    sc["stage"] = sc.apply(stage, axis=1)
    hh, mm = map(int, sc["Time"].iloc[0].split(":"))
    anchor = start.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if anchor > start + dt.timedelta(minutes=5):
        anchor -= dt.timedelta(days=1)          # scoring began before midnight
    secs = np.array([((start + dt.timedelta(seconds=p / sr)) - anchor).total_seconds()
                     for p in triggers])
    epoch = np.floor(secs / 30).astype(int)      # scoring is in 30 s epochs
    ok = (epoch >= 0) & (epoch < len(sc))
    stages = np.full(n_volumes, "none", dtype=object)
    stages[ok] = sc["stage"].values[epoch[ok]]
    mri_on = np.zeros(n_volumes)
    mri_on[ok] = sc["MRIon"].values[epoch[ok]]
    return stages, mri_on


# ---------------------------------------------------------------- conditioning

def condition_phase(block, nuisance_q, remove_global=True):
    """Turn a slice of complex data into analysable phase.

    `remove_global` subtracts the per-volume global phase. It looks like sensible
    denoising and is NOT: it costs a dipolar signal only ~4%, but inflates the noise of
    the projection ~7x, because the global term enters scaled by the sum of the field
    weights. Kept as a switch because the comparison is itself a result.
    """
    ph = np.unwrap(np.angle(block), axis=0)      # safe: no volume-to-volume step > pi/2
    if remove_global:
        # Unwrap the per-slice global reference before subtracting; otherwise slow drift
        # crossing +/-pi injects a 2*pi step into every voxel of that slice.
        global_ph = np.unwrap(np.angle(block.sum(axis=1)))
        ph = ph - global_ph[:, None]
    ph = ph - uniform_filter1d(ph, size=HIGHPASS_VOLUMES, axis=0, mode="nearest")
    return ph - nuisance_q @ (nuisance_q.T @ ph)


def nuisance_basis(motion):
    dmot = np.vstack([np.zeros(6), np.diff(motion, axis=0)])
    q, _ = np.linalg.qr(np.hstack([motion, dmot]))
    return q


# ---------------------------------------------------------------- forward model

def dipole_bz(orientation, source_m, coords_m):
    """B_z of a current dipole in an infinite homogeneous medium, in T per A*m.

    Only B_z matters: MRI phase responds to the field component along B0. A dipole
    oriented along B0 produces no B_z anywhere, so it is not testable this way.

    Verified against the analytic |B| = (mu0/4pi) * Q / d^2 for the perpendicular case.
    Coordinates must be in METRES; leaving them in millimetres is a six-order-of-magnitude
    error that is easy to make and hard to see.
    """
    rel = coords_m - source_m
    dist = np.linalg.norm(rel, axis=1)
    bz = 1e-7 * np.cross(np.broadcast_to(orientation, rel.shape), rel)[:, 2] / dist ** 3
    bz[dist <= 0.008] = 0.0                      # drop the singular core
    return bz


def phase_per_tesla():
    return GAMMA * TE
