from pathlib import Path

import numpy as np
import pytest
import yaml

CONFIG = Path(__file__).resolve().parent / "regression.yml"
params = yaml.safe_load(CONFIG.read_text())["params"]
N_SNAPSHOTS = params["nt"] // params["nt_save"]


def rel_l2_err(cpu, gpu):

    numerator = np.sqrt(np.sum((gpu - cpu) ** 2))
    denom = np.sqrt(np.sum(cpu**2))

    rms = numerator / denom

    return rms


def rel_linf_err(cpu, gpu):

    numerator = np.max(np.abs(gpu - cpu))
    denom = np.max(np.abs(cpu))

    err = numerator / denom

    return err


TOL = 1e-10


@pytest.mark.parametrize("field", ["w", "A"])
@pytest.mark.parametrize("snap", range(N_SNAPSHOTS))
def test_state_matches_numpy_reference(reference, gpu_run, field, snap):

    assert reference[field].shape[0] == N_SNAPSHOTS, (
        f"Reference field snapshots: {reference[field].shape[0]} != N_SNAPSHOTS: {N_SNAPSHOTS}"
    )
    assert gpu_run[field].shape[0] == N_SNAPSHOTS, (
        f"GPU field snapshots: {gpu_run[field].shape[0]} != N_SNAPSHOTS: {N_SNAPSHOTS}"
    )

    ref_field = reference[field][snap]
    actual_field = gpu_run[field][snap]

    l2_err = rel_l2_err(ref_field, actual_field)
    linf_err = rel_linf_err(ref_field, actual_field)

    assert l2_err <= TOL, f"{field} snapshot {snap}: L2 Error {l2_err:.2e}"
    assert linf_err <= TOL, f"{field} snapshot {snap}: Linf Error {linf_err:.2e}"
