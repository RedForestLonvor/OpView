"""Two intra-op threads in every test process, fixed before torch is imported.

The bitwise tests compare with runs recorded on one or two threads and set that count themselves. Two
process-wide states make that not enough:

- An OpenMP worker thread takes PyTorch's thread count as its own MKL thread count once, the first time it asks
  for the count (reductions along a dimension do, elementwise kernels do not); until then it uses MKL's global
  count, read from ``MKL_NUM_THREADS``/``OMP_NUM_THREADS`` when torch is loaded. ``torch.set_num_threads`` later
  changes only the calling thread. The CPU flash-attention kernel calls MKL inside the workers, so after a test
  that reduced along a dimension at 4 or 6 threads, the two-thread Relation run of ``test_masks`` rounds
  differently from the same run in a fresh process.
- float32 ``index_put_(accumulate=True)`` (the backward of indexing with repeated indices) adds through atomics
  on CPU from 32768 elements on more than one thread. Where two threads add into one target the order varies,
  and repeated fine-tuning runs in ``test_finetune`` differ by about 1e-7 at 16 or 20 threads; on two threads
  every target of these tests is added by one thread, in the serial order.

One count for the whole process, set before any worker exists, gives every worker the count the references were
recorded with, whatever the environment's.
"""
import os
import sys

THREADS = 2
if "torch" in sys.modules:
    raise RuntimeError("tests/conftest.py must fix the thread count before torch is imported")
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(THREADS)

import pytest  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(THREADS)


@pytest.fixture(autouse=True)
def intra_op_threads():
    """A test that sets another count leaves the next one at ``THREADS`` again."""
    yield
    torch.set_num_threads(THREADS)
