import argparse
from pathlib import Path

import pytest

import run_experiment
from solver.io_hdf5 import RunReader

BASE_PATH = Path(__file__).resolve().parents[0]


@pytest.fixture(scope="session")
def reference():
    REF_PATH = BASE_PATH / "data" / "run.h5"
    run = RunReader(REF_PATH)

    fields = {"A": run.A, "w": run.vorticity()}

    return fields


@pytest.fixture(scope="session")
def gpu_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("gpu")

    args = argparse.Namespace(
        config=BASE_PATH / "regression_gpu.yml",
        output_dir=out,
        show_init_conds=False,
    )
    run_experiment.main(args)

    run = RunReader(out / "run.h5")

    fields = {"A": run.A, "w": run.vorticity()}

    return fields
