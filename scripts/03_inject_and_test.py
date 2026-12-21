"""Inject known fields, measure what comes back, and test the real data against a null.

The injection is the point. Without it, a null result is uninterpretable: you cannot tell
a real absence from a pipeline that destroys whatever it is given. Recovery is reported
for two slice-timing choices and two global-phase choices, and the measured recovery
fraction then calibrates the detection limit.
"""
import json
import numpy as np

from common import (GAMMA, TE, TR, WORK, condition_phase, nuisance_basis, phase_per_tesla)

AMPLITUDES_PT = [0.0, 20.0, 100.0]      # peak injected field at the strongest voxel
N_SURROGATES = 500
MIN_SHIFT_S = 120                        # keep surrogates well away from the true alignment


def slice_times(n_slices, slice_code=5, slice_duration=None):
    """Per-slice acquisition offsets across the TR.

    The ds005127 NIfTI-1 headers encode `slice_code = 5` (alternating increasing starting
    at the 2nd slice: 1, 3, ..., 0, 2, ...) with `slice_duration = 0.060 s` (50 * 0.060 = 3.0 s).
    Supports standard NIfTI-1 codes: 1 (seq inc), 2 (seq dec), 3 (alt inc), 4 (alt dec),
    5 (alt inc2), 6 (alt dec2).
    """
    dt_slice = float(slice_duration) if slice_duration and slice_duration > 0 else (TR / n_slices)
    if slice_code == 1:
        order = list(range(0, n_slices))
    elif slice_code == 2:
        order = list(range(n_slices - 1, -1, -1))
    elif slice_code == 3:
        order = list(range(0, n_slices, 2)) + list(range(1, n_slices, 2))
    elif slice_code == 4:
        order = list(range(n_slices - 1, -1, -2)) + list(range(n_slices - 2, -1, -2))
    elif slice_code == 5:
        order = list(range(1, n_slices, 2)) + list(range(0, n_slices, 2))
    elif slice_code == 6:
        order = list(range(n_slices - 2, -1, -2)) + list(range(n_slices - 1, -1, -2))
    else:
        order = list(range(0, n_slices))
    taus = np.zeros(n_slices, dtype=np.float64)
    for step, z in enumerate(order):
        taus[z] = step * dt_slice
    return taus


def sample_at(trace, triggers, sr, tau):
    return trace[np.clip((triggers + tau * sr).astype(int), 0, len(trace) - 1)]


def main():
    d = np.load(WORK / "prepared.npz", allow_pickle=True)
    mask, offs, triggers = d["mask"], d["offs"], d["triggers"]
    nrem, w_unit, sr = d["nrem"], d["w_unit"], float(d["sr"])
    n_slices, n_volumes = int(d["n_slices"]), int(d["n_volumes"])
    vol = np.memmap(WORK / "bold_complex.raw", dtype="complex64", mode="r",
                    shape=(n_volumes, n_slices, mask.shape[1], mask.shape[2]))

    sw_n = (d["sw"] - d["sw"].mean()) / d["sw"].std()
    taus = slice_times(n_slices)
    qn = nuisance_basis(d["motion"])

    regress = {"correct": [sample_at(sw_n, triggers, sr, taus[z]) for z in range(n_slices)],
               "volstart": [sample_at(sw_n, triggers, sr, 0.0) for _ in range(n_slices)]}
    regress = {k: [r[nrem] - r[nrem].mean() for r in v] for k, v in regress.items()}

    conds = [(a, g) for a in AMPLITUDES_PT for g in (True, False)]
    num = {c: {k: 0.0 for k in regress} for c in conds}
    den = {k: 0.0 for k in regress}
    proj = {g: np.zeros((n_slices, int(nrem.sum()))) for g in (True, False)}
    ww = np.zeros(n_slices)

    for z in range(n_slices):
        if mask[z].sum() == 0:
            continue
        wz = w_unit[offs[z]:offs[z + 1]]
        ww[z] = (wz ** 2).sum()
        block = np.asarray(vol[:, z][:, mask[z]])
        for key, regs in regress.items():
            den[key] += ww[z] * (regs[z] ** 2).sum()
        s_true = sample_at(sw_n, triggers, sr, taus[z])
        for amp in AMPLITUDES_PT:
            if amp == 0.0:
                blk = block
            else:
                blk = block * np.exp(1j * phase_per_tesla() * amp * 1e-12
                                     * np.outer(s_true, wz))
            for grem in (True, False):
                g = wz @ condition_phase(blk, qn, remove_global=grem)[nrem].T
                if amp == 0.0:
                    proj[grem][z] = g
                for key, regs in regress.items():
                    num[(amp, grem)][key] += g @ regs[z]
        del block

    to_pt = lambda v, key: v / den[key] / (GAMMA * TE) * 1e12
    print(f"{'injected':>9} {'global':>9} {'correct timing':>22} {'volume-start':>20}")
    recovery = {}
    for amp, grem in conds:
        rc = to_pt(num[(amp, grem)]["correct"], "correct") - to_pt(num[(0.0, grem)]["correct"], "correct")
        rv = to_pt(num[(amp, grem)]["volstart"], "volstart") - to_pt(num[(0.0, grem)]["volstart"], "volstart")
        if amp:
            recovery[(amp, grem)] = (rc / amp, rv / amp)
            print(f"{amp:7.0f}pT {('removed' if grem else 'retained'):>9} "
                  f"{rc:9.2f} pT ({rc / amp * 100:6.1f}%) {rv:9.2f} pT ({rv / amp * 100:6.1f}%)")

    # calibrated null: surrogates are circular shifts of the slow-wave trace
    rng = np.random.default_rng(99)
    shifts = rng.integers(int(MIN_SHIFT_S * sr), len(sw_n) - int(MIN_SHIFT_S * sr), N_SURROGATES)
    out = {}
    for grem in (True, False):
        frac = np.mean([recovery[(a, grem)][0] for a in AMPLITUDES_PT if a])

        def beta(trace):
            n = de = 0.0
            for z in range(n_slices):
                if ww[z] == 0:
                    continue
                s = sample_at(trace, triggers, sr, taus[z])[nrem]
                s = s - s.mean()
                n += proj[grem][z] @ s
                de += ww[z] * (s ** 2).sum()
            return n / de / (GAMMA * TE) * 1e12

        obs = beta(sw_n)
        null = np.array([beta(np.roll(sw_n, s)) for s in shifts])
        p = (1 + int((np.abs(null - null.mean()) >= abs(obs - null.mean())).sum())) / (len(null) + 1)
        out[str(grem)] = {"observed_pT": obs, "calibrated_pT": obs / frac,
                          "null_sd_pT": float(null.std()), "p": p,
                          "recovery_fraction": float(frac),
                          "detection_limit_3sigma_pT": float(3 * null.std() / frac)}
        print(f"\nglobal phase {'removed' if grem else 'retained'}:"
              f"\n   observed {obs:10.1f} pT (calibrated {obs / frac:10.1f} pT)"
              f"\n   null SD  {null.std():10.1f} pT over {len(null)} surrogates, p = {p:.3f}"
              f"\n   3-sigma detection limit = {3 * null.std() / frac:8.1f} pT")

    results = {"recovery": {f"{a}pT_global_{'removed' if g else 'retained'}":
                            {"correct_timing": c, "volume_start": v}
                            for (a, g), (c, v) in recovery.items()},
               "tests": out}
    (WORK / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {WORK / 'results.json'}")


if __name__ == "__main__":
    main()
