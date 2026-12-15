# Large-box Euclidean TST rate measurement

This standalone package measures the physical TST rate using the adopted,
frozen large-box NN. It needs no trainer, PyTorch, reference correlators or
training/validation measurements. C++17 and Bash run the simulation; Python
with NumPy analyzes the saved measurement records on either the cluster or laptop.

## Build and run

Copy this folder to the cluster, keeping its relative layout. From this folder:

```bash
bash build.sh
bash run.sh
```

Build once before launching parallel jobs. Do not recompile an executable that
is being used by active or resumable jobs. The sampler uses ordinary CPU threads,
with no OpenMP, BLAS or GPU dependency.

Edit [run.sh](./run.sh) by hand:

| Parameter | Default | Meaning |
|---|---:|---|
| `TEMP` | 0.1 | Adjustable physical temperature |
| `SIZE` | 50 | Fixed box length |
| `N_x` | 1024 | Fixed lattice sites |
| `G2` | 1 | Fixed gauge coupling squared |
| `N_ENS` | 16 | Independent HMC chains in this job |
| `M` | 100 | Measurements per chain **after** warm-up |
| `N_THREADS` | 4 | CPU threads; match the allocated CPUs per task |

For example, use `#SBATCH --cpus-per-task=4` with `N_THREADS=4`. Each process
runs at most `min(N_ENS,N_THREADS)` chains concurrently. Multiple jobs may share
the executable and output parent directory; each creates a distinct run folder.

The direct invocation is:

```text
./measure.out N_ENS M N_THREADS TEMP N_x SIZE G2 [SEED|auto [OUT_DIRECTORY]]
```

The geometry is checked by C++; only temperature may change. Automatic seeds
are the default. Explicit seeds reproduce streams; do not reuse overlapping
manual seed ranges across jobs. With this chain-seed schedule, leave at least
N_ENS between manually chosen master seeds. The analysis rejects reused streams.

## Measurement procedure

1. Start each chain from the bundled bank used in the completed large-box
   thermalisation test. Even chain indices use ordinary starts and odd indices
   use crossing-positive starts, with seeded cyclic selection. The bank has ten
   fields of each kind and is an initialization bank, not an asserted equilibrium
   ensemble at a new temperature.
2. Discard `N_THERM=5000` HMC iterations. Every iteration draws constrained
   thermal momenta, follows the true Hamiltonian for a random integer number of
   MD steps, then accepts using the frozen NN bias. Rejection retains the old
   coordinates and counts as an iteration. The current bias-only acceptance
   convention is preserved; the small physical MD energy error is monitored.
3. After each further `HMC_ITERATIONS_BETWEEN_MEASUREMENTS=100` iterations,
   record one field. Repeat until each chain has exactly M measurements.
   Total iterations per chain are therefore `5000 + 100*M`.
4. For every recorded field, draw **16 independent constrained thermal velocities**.
   Use each velocity at all three displacements. Cool a copy of the starting
   field once and every endpoint, with minimum scalar modulus threshold 0.3.
   Use the corrected lifted, gauge-covariant integer vacuum label. A GD failure
   aborts the chain; it is never counted as a noncrossing event or discarded.
5. Reweight the measured absolute vacuum changes and extrapolate to zero
   displacement using the full three-displacement covariance. The NN score
   selects configurations; it never replaces the physical GD crossing test.

Additional settings are clearly grouped near the top of
[measure.cpp](./measure.cpp). Defaults are HMC reference duration 1, uniformly
randomized durations strictly between 0.5 and 2 (mean about 1.25), MD step about
$a/8$, GD step 0.01, GD failure cap 100000, and checkpoint interval 100 iterations.
With this lattice, the actual MD step is $1/164$ and segment lengths are 83–327
steps. The symmetric fourth-order integrator, momentum projection, NN inference
and bias floor match the adopted large-box sampler.

At $T=0.1$, the displacements are 0.06,0.04,0.02. At another temperature:

$$
\epsilon(T)=\epsilon(0.1)\sqrt{\frac{0.1}{T}}.
\tag{1}
$$

The weights and floor remain frozen. The initial bank is still the $T=0.1$
bank, while all HMC and probe momenta use the requested TEMP. The 5000-iteration
warm-up is a provisional working choice from the $T=0.1$ large-box test; it is
not automatically validated at a different temperature. Change N_THERM in
the C++ driver if a different warm-up is chosen, and rebuild before new runs.

## Outputs and restart

Each invocation creates `Out/run_<unique_ID>/`, containing `plan.json`,
`native.conf`, `contract.txt`, `status.txt`, and one `chain_<index>/` folder.
The saved run plan records temperature, geometry, seeds, initial-bank indices,
model/source fingerprints, bias floor and all measurement settings.

Each chain saves:

- `history.csv`: chronological HMC diagnostics, including accepted/rejected
  iterations, score/bias, energy, MD energy error and Gauss residual.
- `measurements.csv`: three rows per measured field, with GD counts, weights,
  field diagnostics and the independent probe seed.
- `coordinates.f64`: the measured coordinates only, for replay checks.
- `probes.i32`: signed vacuum changes and endpoint GD step counts for all
  sixteen directions and three displacements.
- `checkpoint_<cycle>.txt`, `commit.txt`, `state.json`: the current exact
  state/RNG checkpoint and committed output lengths.

All material progress is saved externally. Checkpoints are committed every
100 iterations, after every complete measurement, and on graceful stopping.
Interrupt with SIGINT/SIGTERM; the active HMC iteration/probe record finishes
before committing. Give the process time to finish that record before a
forced kill. No half-measured field is used in the analysis.

Resume from this package directory, with the same executable, sources, weights,
bank and run configuration:

```bash
./measure.out --resume Out/run_ID 4
```

Only the thread count may change on resume. Exact sampling RNG state is restored;
any uncommitted output tails are truncated after checkpoint validation. Each
measurement has a separate deterministic probe stream. A lock prevents two
writers from resuming the same run. After an uncatchable kill, remove a stale
`run.lock` only after confirming no process is writing that run. An incomplete
chain with no initial commit is refused for manual inspection, not silently erased.

An optional environment variable `RATE_MAX_SECONDS` requests a graceful
wall-time stop, e.g. `RATE_MAX_SECONDS=300 ./measure.out ...`. Interrupted runs
exit with code 75, failures with code 1, completed runs with code 0. Superseded
checkpoints are removed; historical field arrays are saved only at measurements.
At M=100, coordinates occupy about 2.46 MB per chain, plus histories/probes/current
checkpoint. No full warm-up configuration archive is needed.

## Analysis and combining jobs

To download all output as one archive, after stopping or finishing the jobs:

```bash
bash zip_output.sh
```

This creates `rate_output.zip` containing the entire `Out/` directory, including
all runs and checkpoints. Originals are kept. The script refuses existing
archive names and locked runs. Do not start or resume jobs during archiving.
Edit INPUT and ARCHIVE in [zip_output.sh](./zip_output.sh) if needed.

After the relevant runs have completed, use Python with NumPy:

```bash
python3 analyze.py Out/run_ID
python3 analyze.py Out
```

To compare the default quadratic extrapolation with a linear correction:

```bash
python3 analyze.py Out --compare-fits
```

This reads the data once and uses the same covariance and whole-chain refits
for both models. It saves `fit_comparison.json`, `.tsv` and `.md`, including
the paired uncertainty of their difference. The standard rate table remains
the quadratic result. Completed comparison groups are retained in
`fit_comparison_groups/` if analysis is interrupted.
An optional comparison plot is generated by
`python3 auxiliary/report_results.py Out --compare-fits` (requires Matplotlib).

The second command pools compatible complete runs, grouping temperatures and
different numerical protocols separately. Active, incomplete or failed runs
are refused rather than selecting whichever chains finished first. For a
specific completed job, point directly to its run folder. Reused sampling seeds
are rejected. The saved binary probes are checked against the crossing totals.

Outputs are `rate_results.json`, `rate_results.md` and `TST_rates.tsv` in the
analyzed directory. They contain finite-displacement rates and statistical
errors, the quadratic zero-displacement rate/error, covariance, hit counts,
weight concentration, numerator dominance, early/late consistency checks and
separate ordinary/high-start estimates. Initialization and temporal contrasts
are diagnostic; their nominal two-SE flags are not multiple-testing corrected.
Progress is printed every 100 chains (adjust with `--progress-every`). Completed
temperature groups are also saved under `analysis_groups/`, so their results
survive an interruption during a later group. The final JSON records the
analysis-script fingerprint, protocols and sampling seeds.
The report flags poor quadratic-fit diagnostics and differences between
separately extrapolated starting ensembles, in addition to the finite-guide
contrasts. These flags do not add a systematic-error estimate to the quoted SE.

For $B(X)=\eta+s(X)$, the analysis uses $w=\eta/B(X)$; its constant numerator
scale cancels. The measured estimator is

$$
\widehat\Gamma_\epsilon=
\frac{\sum_i w_i\,\frac1{16}\sum_{d=1}^{16}|\Delta n_{id}(\epsilon)|}
     {L\epsilon\sum_i w_i}.
\tag{2}
$$

Both directions count. HMC sampling time is not a rate normalization.
Finite-displacement covariances use whole independent measurement-chain
jackknifes. For the fit $\Gamma_\epsilon=\Gamma_0+c_2\epsilon^2$, every
delete-one-chain sample recomputes its covariance and refits. No training or
validation uncertainties enter. At least five chains and adequate crossing
support are required for a reported extrapolation. Unresolved estimates are
marked explicitly; sparse zero counts never produce a misleading zero error.
These statistical errors do not include thermalisation, finite GD/MD, volume,
lattice-spacing or extrapolation-model systematics.

## Essential package

Runtime needs `measure.cpp`, `methods.cpp`, `methods.h`, `network.cpp`,
`network.h`, `weights/model.txt`, `initials/bank.bin`, and the build/run scripts.
`analyze.py` and NumPy are needed for rate estimation and statistical errors.
The two small metadata files and this README describe provenance and usage.
No files outside this directory are required.

Output directories, downloaded ZIP archives, local executables and caches are
excluded by `.gitignore`; the frozen model and small initialization bank remain
part of the reproducible package. Optional validation/report scripts belong
under `auxiliary/`, with generated results kept inside the analyzed output folder.

Optional numerical checks and a PDF/plot report can be run with:

```bash
python3 auxiliary/check_statistics.py
python3 auxiliary/report_results.py Out
```

The report helper additionally requires Matplotlib. It reads the completed
`rate_results.json` and saves its figures/PDF under `Out/analysis_report/`;
it does not rerun the simulation or change the primary rate estimates.
