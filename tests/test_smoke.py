import importlib

import numpy as np
import pytest

MODULES = [
    "hosync",
    "hosync.structures",
    "hosync.dynamics",
    "hosync.observables",
    "hosync.probes",
]


@pytest.mark.parametrize("name", MODULES)
def test_package_imports(name):
    assert importlib.import_module(name) is not None


def test_scientific_stack_imports():
    import h5py
    import networkx
    import scipy
    import xgi
    import yaml

    for mod in (scipy, networkx, xgi, h5py, yaml):
        assert mod is not None


def test_numba_compiles_and_is_parallel():
    import numba
    from numba import njit, prange

    @njit(parallel=True, cache=False)
    def _reduce(x):
        total = 0.0
        for i in prange(x.size):
            total += x[i]
        return total

    x = np.ones(1000)
    assert _reduce(x) == pytest.approx(1000.0)
    assert numba.get_num_threads() >= 1
