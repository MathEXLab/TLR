# TLR Regression Test

This directory contains pytest-based regression tests for the TLR (Time-Lagged Recurrence) repository.

## Test Overview

The regression test uses the `../data/datasets/lorenz_small.txt` dataset to verify that:
1. Data loading works correctly
2. TLR computation functions work as expected
3. Results are saved in the correct format (JSON)
4. Basic sanity checks on the computed values

## Installation

First, install the required dependencies:

```bash
pip install -r tests/requirements.txt
```

## Running the Test

### Option 1: Using pytest from TLR root directory
```bash
pytest tests/test_regression.py -v
```

### Option 2: From test directory
```bash
cd test
pytest test_regression.py -v
```

### Option 3: Using the shell script
```bash
./test/run_test.sh
```

### Option 4: Run specific test
```bash
pytest tests/test_regression.py::test_data_loading -v
```

## Test Details

The test performs the following operations:
1. **Data Loading**: Loads `lorenz_small.txt` and verifies the data format
2. **TLR Computation**: Runs the complete TLR pipeline:
   - Computes exceedances
   - Computes local dimension (d1)
   - Computes persistence (theta)
   - Computes alphat for multiple time lags
3. **Result Verification**: Checks that:
   - All output files are created correctly
   - JSON files contain valid data
   - Alpha values are in the expected range [0,1]
   - Basic statistics are reasonable

## Test Parameters

- **Dataset**: `../data/datasets/lorenz_small.txt` (10,000 data points)
- **Quantile**: 0.99
- **Time lags**: [5, 10, 20] (smaller values for the small dataset)
- **Theiler window**: 0
- **Distance metric**: l=0 (original alpha)

## Expected Output

When the test passes, you should see:
```
==================================================
✓ ALL TESTS PASSED!
==================================================
```

## Troubleshooting

If the test fails, check:
1. That `../data/datasets/lorenz_small.txt` exists
2. That all required Python packages are installed
3. That the TLR scripts are accessible from the test script

## Further Tests: test_indices.py

`test_indices.py` checks the neighbours and the indices for every state, on Lorenz data and on four years of
500 hPa height from ERA5 (`fixtures/era5_z500.txt`), with and without a Theiler window and distance weights:

- against results saved from the library before any change (`fixtures/indices_checks.json`);
- against the definitions, written out one state at a time without using the library;
- with the distances computed in separate parts (`n_jobs`), which must not change the neighbours.

The same checks run on `scripts/local_indices_blocks.py` and `scripts/local_indices_gpu.py`, which must give the same
numbers as `scripts/local_indices.py`. The second needs PyTorch: without it these tests are skipped, and without a GPU
they run on the CPU.

It takes a few seconds: `pytest tests/test_indices.py -v`. One test is marked as an expected failure. It
records a known limit: `local_indices.py` stops with an error when states are exactly equally far at the
threshold.

## On GitHub

`.github/workflows/regression.yml` runs all tests on Linux, on every push to `main` and on every pull request.
`regression-mac.yml` runs the same tests on a Mac, on every push to `main`. GitHub sometimes has no Mac free: it then
cancels these jobs after about 20 minutes, although no test has failed. "Re-run failed jobs" on the page of the run
starts them again.

## Test Cleanup

The test automatically cleans up temporary files after completion.
