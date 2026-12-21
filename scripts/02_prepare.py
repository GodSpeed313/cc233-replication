"""Prepare the run: decompress, mask, align EEG to images, stage sleep, build the field model.

Prints the validation checks. Do not trust anything downstream if these do not hold:
  * alignment peaks at offset 0 and falls off sharply either side
  * slow-wave amplitude orders N3 > N2 > N1 > Wake > REM, with REM lowest
"""
import glob
import json
import numpy as np

from common import (DATA, WORK, ACQ, SES, SUB, TR, brain_mask, decompress_bold,
                    dipole_bz, align_offset, load_eeg, nifti_header, recording_start,
                    sleep_stages, slow_wave_trace, volume_triggers)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    nii = glob.glob(str(DATA / SUB / SES / "func-complex" / f"*{ACQ}_bold.nii.gz"))[0]
    vol, hdr = decompress_bold(nii, WORK / "bold_complex.raw")
    nx, ny, nz, nt = hdr["dim"]
    print(f"image: {nx}x{ny}x{nz}, {nt} volumes, dtype {hdr['datatype']} "
          f"({'complex64' if hdr['datatype'] == 32 else 'NOT COMPLEX'}), TR {hdr['pixdim'][3]} s")
    assert hdr["datatype"] == 32, "func-complex should be complex64; phase is required"

    eeg, names, sr, vmrk = load_eeg()
    all_triggers, n_trig = volume_triggers(vmrk, n_volumes=None)
    print(f"EEG: {len(names)} ch at {sr:.0f} Hz; {n_trig} volume triggers for {nt} images "
          f"({n_trig - nt} spare), median interval "
          f"{np.median(np.diff(all_triggers)) / sr:.4f} s")

    motion = np.loadtxt(glob.glob(str(DATA / "derivatives/afni_proc_motionpars" / "**"
                                      / f"*{ACQ}*.1D"), recursive=True)[0])[:nt]
    offset, scores = align_offset(motion, eeg, all_triggers, sr)
    print("alignment by head motion (independent of slow waves):")
    for off, r in sorted(scores.items()):
        print(f"   offset {off:+d}: r = {r:+.4f}{'   <-- chosen' if off == offset else ''}")
    assert offset == 0, f"unexpected alignment offset {offset}; investigate before continuing"
    triggers = all_triggers[offset:offset + nt]

    start = recording_start(vmrk)
    stages, mri_on = sleep_stages(start, triggers, sr, nt)
    nrem = np.isin(stages, ["N2", "N3"]) & (mri_on == 1)
    print(f"\nN2+N3 volumes with scanner on: {nrem.sum()} of {nt} "
          f"= {nrem.sum() * TR / 60:.1f} min")

    sw = slow_wave_trace(eeg, names, sr)
    print("\nslow-wave amplitude by stage (SD, uV) -- REM must be lowest:")
    width = int(round(TR * sr))
    for st in ["N3", "N2", "N1", "Wake", "REM"]:
        sel = stages == st
        if sel.sum() < 20:
            continue
        seg = np.concatenate([sw[p:p + width] for p in triggers[sel][:400]])
        print(f"   {st:5s} {seg.std():6.2f}")

    mask = brain_mask(vol)
    offs = np.cumsum([0] + [int(mask[z].sum()) for z in range(nz)])
    print(f"\nbrain mask: {int(mask.sum())} voxels ({100 * mask.mean():.1f}% of the field of view)")

    # voxel coordinates in METRES, then a frontal dipole as the forward field model
    ijk = np.concatenate([np.stack([np.nonzero(mask[z])[1], np.nonzero(mask[z])[0],
                                    np.full(int(mask[z].sum()), z)], 1) for z in range(nz)])
    ras = ((hdr["srow"][:, :3] @ ijk.T).T + hdr["srow"][:, 3]) / 1000.0
    source = np.array([ras[:, 0].mean(), np.percentile(ras[:, 1], 97) - 0.020,
                       ras[:, 2].mean() + 0.010])
    check = dipole_bz(np.array([1.0, 0, 0]), np.zeros(3), np.array([[0.0, 0.05, 0.0]]))
    print(f"forward-model check: 1 A*m dipole at 5 cm -> {abs(check[0]):.4e} T "
          f"(analytic {1e-7 / 0.05 ** 2:.4e} T)")
    assert abs(abs(check[0]) - 1e-7 / 0.05 ** 2) < 1e-12, "Biot-Savart check failed"

    bz = dipole_bz(np.array([1.0, 0, 0]), source, ras)
    w_unit = bz / np.abs(bz).max()

    np.savez(WORK / "prepared.npz", mask=mask, offs=offs, triggers=triggers, sw=sw,
             nrem=nrem, motion=motion, w_unit=w_unit, sr=sr, n_volumes=nt, n_slices=nz,
             stages=stages.astype(str))
    (WORK / "prepared.json").write_text(json.dumps(
        {"n_nrem": int(nrem.sum()), "n_voxels": int(mask.sum()), "alignment_offset": offset,
         "alignment_scores": scores, "n_slices": int(nz), "n_volumes": int(nt)}, indent=2))
    print(f"\nsaved -> {WORK / 'prepared.npz'}")


if __name__ == "__main__":
    main()
