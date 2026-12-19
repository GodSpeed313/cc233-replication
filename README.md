# cc233-replication

An independent computational test of **Claude Conjecture #233** — *"Magnetic fields from
neuronal currents may directly shift MRI phase during human sleep slow waves"* — on one
subject-night of the public dataset the original analysis used.

**Result: no detection, and — more usefully — a measured noise floor showing that this
analysis is nowhere near sensitive enough for the claim, and that more data alone does not
obviously fix it.**

![Calibration and sensitivity](figures/cc233_results.png)

## Summary of findings

| | |
|---|---|
| Injected signal recovered, correct slice timing | **101%** (20 pT → 20.24 pT; 100 pT → 101.20 pT) |
| Injected signal recovered, volume-start timing | **−4.6%** |
| Measured 3σ noise floor, global phase retained | **369 pT** |
| Measured 3σ noise floor, global phase removed | **2,772 pT** |
| Field a neuronal source plausibly produces | 1–10 pT |
| Observed effect, global phase retained | +138 pT, p = 0.28 (500 surrogates) |
| Observed effect, global phase removed | −1,373 pT, p = 0.13 |

### 1. The pipeline is calibrated and honest

Known magnetic fields were added to the real complex MRI data as a frontal-dipole B_z
pattern, scaled by the measured slow-wave trace at each slice's own acquisition time. The
identical analysis then recovered them at **96.8–101.2%**, with the same fraction at 20 pT
and 100 pT, so the response is linear. A null result from this pipeline is a real null and
not an artifact of the processing.

### 2. Slice timing is decisive

Sampling the EEG at the volume trigger instead of each slice's own acquisition time drops
recovery from 101% to **−4.6%** — a 21-fold attenuation that also flips sign. With a 3 s TR
and slow waves near 1 Hz, slices within one volume sample opposite phases of the wave and
cancel.

This independently confirms, and puts a number on, a claim made in a preliminary public
report. **ds005127 does not ship slice timing in its metadata**, so any reanalysis has to
assume or search over it.

### 3. Removing global phase is harmful, and tells you something

Subtracting the per-volume global phase — a standard-looking denoising step — made the
noise **7× worse** (surrogate SD 894 pT vs 124 pT), because the per-slice global term enters
the projection scaled by the sum of the field weights. It costs a genuine dipolar signal
only 4.4%, so it is not deleting neuronal signal; it is adding noise.

Separately, the real data's projection swings from +140 pT to −1,329 pT depending only on
whether that term is removed, while an injected dipole barely moves. Whatever dominates the
real-data projection is global rather than dipolar.

### 4. The sensitivity gap

The measured floor is 369 pT against an expected 1–10 pT signal: short by a factor of
**37 to 277**. Naive arithmetic assuming independent samples gives 10.4 pT and is wrong by
~35×, because this phase noise is strongly correlated across voxels and across time.

Scaling as 1/√hours, the original study's 64 h would reach about **58 pT** — still above the
range a neuronal source should produce. That does not refute the original: better
physiological correction and a better source model could plausibly buy 10–40×, and the
original reports using each sleeper's own functional networks rather than a single dipole.
But the gap is large, nobody appears to have shown that it closes, and this repository
gives a concrete number to argue with.

## What this does and does not show

**Does:** that per-slice timing is essential; that global-phase removal hurts; that a
straightforward implementation of this analysis has a ~369 pT floor on 1.6 h of sleep;
that an injection-calibrated pipeline finds nothing at that sensitivity.

**Does not:** refute conjecture #233. One subject-night, one crude source model, no
physiological noise regression. The absolute slope of 0.67 was not reproduced or attempted,
because recovering it needs an EEG lead-field calibration the published description does
not specify.

## Reproducing

```bash
pip install numpy scipy pandas matplotlib
python scripts/01_download.py      # ~8 GB from OpenNeuro S3
python scripts/02_prepare.py       # alignment, sleep staging, slow-wave extraction
python scripts/03_inject_and_test.py
python scripts/04_figure.py
```

Data: [OpenNeuro ds005127](https://openneuro.org/datasets/ds005127), Picchioni, Duyn and
de Zwart, CC BY 4.0. Subject `sub-00078`, session 2, run `acq-20170309T0153` — chosen for
having the most N2+N3 sleep with the scanner on of any run in the dataset (96.5 min).

## Validation checks

Both ran before any result was trusted:

- **Clock alignment**, settled independently of the hypothesis. fMRI framewise displacement
  against an EEG movement index peaks at zero offset (r = 0.371), falling to 0.138 and 0.044
  at one and two volumes. The dataset has 2,625 volume triggers but 2,623 images; the two
  spares are at the end.
- **The EEG is real sleep.** Band-passed frontal slow-wave amplitude orders
  N3 21.2 µV > N2 11.6 > N1 11.3 > Wake 10.5 > **REM 4.6**. REM lowest is the physiological
  signature.

## Errors found along the way

Recorded because both produce confident, meaningless nulls and both are easy to make:

1. **Whole-run complex referencing.** Referencing each voxel to its whole-run complex mean
   gave a phase SD of 1.508 rad, near the 1.81 of uniform random phase — 5.1 rad of drift
   across two hours collapses the mean toward zero. The data is clean: volume-to-volume
   steps have SD 0.088 rad with *zero* exceeding π/2, and magnitude SNR is 27.
2. **Units.** Voxel coordinates left in millimetres inside a Biot–Savart denominator,
   corrupting the field model by six orders of magnitude. Caught by checking against the
   analytic value for a current dipole, which the corrected code matches to five digits.

## Method notes

- Phase: unwrapped over time, high-passed at 63 s, motion and derivatives regressed out.
  Residual SD 0.433 rad, dominated by respiration rather than thermal noise.
- Pooling: all 88,126 brain voxels projected coherently through the predicted B_z pattern.
  Incoherent per-voxel pooling is ~300× less sensitive and cannot reach picotesla fields.
- Nulls: 500 circular time shifts of the slow-wave trace, pushed through the identical
  analysis, so any search over parameters is priced in.

## Licence

MIT for the code. The dataset is CC BY 4.0 and is not redistributed here.
