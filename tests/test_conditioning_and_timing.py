"""Regression tests for phase unwrapping, trigger offset scoring, and NIfTI slice timing."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import common  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "inject_and_test",
    Path(__file__).resolve().parents[1] / "scripts" / "03_inject_and_test.py",
)
inject_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inject_mod)


def test_condition_phase_unwraps_global_reference():
    """Shared slow drift crossing +/-pi must not inject 2*pi steps when remove_global=True."""
    rng = np.random.default_rng(0)
    nt, nv = 400, 120
    drift = np.linspace(0.0, 5.1, nt)
    noise = rng.normal(0.0, 0.08, size=(nt, nv))
    block = np.exp(1j * (drift[:, None] + noise)).astype(np.complex64)
    q = np.zeros((nt, 1), dtype=np.float64)

    ph_removed = common.condition_phase(block, q, remove_global=True)
    ph_retained = common.condition_phase(block, q, remove_global=False)

    # Without unwrapping the per-slice global reference, crossing pi causes ~2*pi jumps.
    assert np.max(np.abs(np.diff(ph_removed, axis=0))) < 1.5
    assert ph_removed.std() <= ph_retained.std() * 1.15


def test_volume_triggers_returns_all_for_alignment():
    """volume_triggers(vmrk, n_volumes=None) returns all R128 markers so offsets > 0 are scored."""
    vmrk = "\n".join(f"Mk{i+1}=Response,R128,{100 + i * 750},1,0" for i in range(12))
    all_trigs, n_total = common.volume_triggers(vmrk, n_volumes=None)
    assert n_total == 12
    assert len(all_trigs) == 12
    sliced, _ = common.volume_triggers(vmrk, n_volumes=10)
    assert len(sliced) == 10


def test_slice_times_nifti_code5_alternating():
    """NIfTI slice_code=5 (alternating increasing starting at 2nd slice) shifts slice 0 by TR/2."""
    taus = inject_mod.slice_times(50, slice_code=5, slice_duration=0.060)
    assert np.isclose(taus[1], 0.0)
    assert np.isclose(taus[3], 0.060)
    assert np.isclose(taus[0], 1.500)
    assert np.isclose(taus[48], 2.940)
