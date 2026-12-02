import time

import llvmlite
import numba
import numpy as np
from numba import njit, prange


@njit(parallel=True)
def sum_trig(x):
    total = 0.0
    for i in prange(x.size):
        total += np.sin(x[i]) ** 2 + np.cos(x[i]) ** 2
    return total


def main():
    x = np.linspace(0.0, 10.0, 1_000_000)

    t0 = time.perf_counter()
    sum_trig(x[:16])
    compile_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    total = sum_trig(x)
    run_s = time.perf_counter() - t0

    rel_err = abs(total / x.size - 1.0)

    print("numba           ", numba.__version__)
    print("llvmlite        ", llvmlite.__version__)
    print("numpy           ", np.__version__)
    print("default threads ", numba.config.NUMBA_DEFAULT_NUM_THREADS)
    print("active threads  ", numba.get_num_threads())
    print("threading layer ", numba.threading_layer())
    print("compile time    ", round(compile_s, 3), "s")
    print("run time        ", round(run_s, 5), "s")
    print("relative error  ", rel_err)

    assert rel_err < 1e-8, "parallel reduction returned a wrong answer"
    print("NUMBA SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
