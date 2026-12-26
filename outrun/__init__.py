import os

# The network is tiny: sharing its sums between processor cores costs more than it gains.
# This has to be set before NumPy is loaded.
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")
