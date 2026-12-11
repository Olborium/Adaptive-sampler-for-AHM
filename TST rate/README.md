# TST rate: minimal measurement package

This component runs independent chains with one frozen NN bias, applies physical
thermal probes and measures the TST rate using the gauge-covariant CS vacuum label.
**Statistical errors come entirely from these measurement chains.** Training
losses, prediction error bars and training/validation configurations never enter
the rate or its reported statistical uncertainty.

## Files needed for an actual measurement only

Preserve this relative layout when transferring the minimal package:

```text
network.h
network.cpp
weights/T0.1_guide0.02/model.txt
TST rate/
    methods.h
    methods.cpp
    measure.cpp
    run.py
    analyze.py
    run.sh
    parameters.json
    requirements.txt
    README.md
```

No PyTorch, Python NN architecture, `.pt` checkpoint, trainer, labelled training
dataset or reference rate-measurement archive is required.
The native model file already contains the input normalization and geometry.
[Weight metadata](../weights/T0.1_guide0.02/metadata.json) is useful provenance
but is not read at runtime. The local verification record is likewise optional.

Numerical checks are recorded in [verification.json](./verification.json).
They cover vacuum/gauge readout, native restart reproducibility and
statistical-analysis identities. Their short runs are not physical rate or thermalisation benchmarks.

Runtime requirements: a C++17 compiler, Bash, Python 3 and NumPy. Install the
small [rate-only requirements](./requirements.txt), not the training environment.
The default model has Nx = 256 and L = 12.5; changing those parameters requires
compatible weights. Temperature transfer is not automatically validated.

## Build and run

Edit [parameters.json](./parameters.json) before starting. From this folder:

```bash
python3 -m pip install -r requirements.txt
bash run.sh build
bash run.sh run --out runs/T0.1
```

The run command also builds if needed, launches the chains and analyzes their
committed output on completion. Compilation uses immutable versioned executable
names so it cannot replace a binary used by a live run. Set `PYTHON`, `CXX` and
`WORKERS` as needed; workers are independent single-core processes, with a cap of
five. Example:

```bash
PYTHON=/path/to/python CXX=c++ WORKERS=4 bash run.sh run --out runs/T0.1
```

To stop and later continue:

```bash
# Ctrl-C requests a checkpoint after the current HMC/probe record finishes.
bash run.sh run --out runs/T0.1 --resume

# Alternatively cap each chain invocation's runtime; outputs remain resumable.
bash run.sh run --out runs/bounded --max-seconds 600
bash run.sh run --out runs/bounded --resume

# Reanalyze saved measurements without evolving fields or evaluating the NN:
bash run.sh analyze --out runs/T0.1
```

A capped/interrupted run exits with code 75; numerical errors exit with code 1.
Inspect logs after an error. Resume requires identical physical parameters,
selected weights, native source, compiler-produced executable and chain seeds.
It restores the last committed state/RNG and discards only uncommitted output
tails, after checking checkpoint validity. Current checkpoints are retained;
superseded checkpoints are removed to bound storage. A `run.lock` prevents
concurrent coordinators. After an uncatchable kill, remove that lock only after
confirming the interrupted coordinator and all its child processes have stopped.

Do not run analysis while the coordinator is active. Partial analysis is allowed
after stopping, but needs a committed state for every chain and measured records
in every chain before quoting a pooled rate. Never treat early completion of
some chains as permission to discard the others.

## Default measurement

| Parameter | Default |
|---|---:|
| Temperature / length / sites | 0.1 / 12.5 / 256 |
| Gauge coupling squared | 1 |
| MD step | a/8 |
| Independent chains | 8 |
| Discarded warm-up cycles per chain | 49,152 |
| Subsequent measurement cycles per chain | 8,192 |
| Labelled field cadence | Every 32 cycles, including rejected-state residence |
| NN bias floor | 3.0065974802423407e-6 |
| Proposal mixture | 80% uniform 10–31 MD steps; 20% uniform 82–246 steps |
| Probe directions per field | 16 |
| Measurement displacements at T = 0.1 | 0.06, 0.04, 0.02 |
| GD step / stopping minimum modulus | 0.01 / 0.3 |
| GD failure cap | 100,000 steps; abort rather than invent a label |

These defaults are a reproducible starting prescription, **not a demonstrated
optimal warm-up or guaranteed precision**. Each chain starts from its own small
random perturbation of the ordinary vacuum. All chains use the same narrow NN;
there is no replica exchange or hidden dependence on broader-guide models.
Inspect the measured histories and, when needed,
compare separately declared longer warm-ups or bias floors.

At another temperature, the runner uses
`epsilon = reference_epsilon * sqrt(reference_temperature / T)`.
The frozen NN and floor are unchanged unless explicitly supplied otherwise.
Keeping this scale preserves the thermal-probe target at fixed coordinates; it
does not establish that the transferred sampler covers the new equilibrium
distribution adequately.

## Sampling and vacuum readout

Each HMC cycle draws physical Gaussian momenta, projects them onto Gauss's
constraint, evolves with the existing symmetric fourth-order integrator, and
accepts according to the frozen NN multiplier `eta + score`. Rejections retain
the previous coordinates and still count as cycles. The small-step
convention omits the physical MD-energy acceptance correction. Every cycle
records Delta H/T and the trial Gauss residual so this approximation can be
assessed; it is not exact finite-step HMC.

At each selected field X, draw 16 fresh constrained thermal velocities. For each
velocity, reuse the direction at all three displacements and compare GD labels
of X and X + epsilon*v. Measurement draws use a separate per-record seed and do
not consume the sampling RNG. Full coordinates and probe outcomes are saved to
allow later checks. The original configuration is relaxed once per record.

[methods.cpp](./methods.cpp) contains the gauge-covariant integer readout:

$$
n_{\rm GD}=\operatorname{nint}\!\left[
N_{\rm CS}^{\rm lift}+\frac{1}{2\pi}\sum_j
\operatorname{Arg}(\phi_j^*U_j^*\phi_{j+1})\right].
\tag{1}
$$

The continuous CS lift starts from the input real gauge potential and
accumulates actual GD link rotations. The bracket is integral in exact arithmetic;
the code aborts if its rounding residual exceeds 1e-6. Cooling stops after the
first update at which every scalar modulus exceeds 0.3. 

The NN supplies a known positive sampling multiplier. All crossing counts use
Eq. (1). Predictor inaccuracies affect efficiency and exploration; they are not
substituted for physical outcomes or added as training-derived rate errors.

## Rate estimator and its own statistical errors

For retained field i and displacement epsilon, let Y be the mean absolute
sector change over the 16 probes. With W the frozen logarithmic bias,
the finite-displacement rate per unit length is

$$
\widehat\gamma(\epsilon)=
\frac{\sum_i e^{-W_i}\,Y_i(\epsilon)}
     {\epsilon L\sum_i e^{-W_i}},\qquad
Y_i(\epsilon)=\frac1{16}\sum_{d=1}^{16}|\Delta n_{i,d}(\epsilon)|.
\tag{2}
$$

Both crossing directions are counted; there is no extra factor one half. The
unknown biased-ensemble normalization cancels in the ratio. Absolute jumps,
rather than just an indicator, retain events with a sector change larger than
one. The numerator and denominator always use the same retained fields.

The main uncertainty is a delete-one-**chain** jackknife. Recompute the full
ratio omitting each independent chain. If there are C chains and the resulting
rate vectors are g(-c), their covariance is

$$
\widehat\Sigma=\frac{C-1}{C}\sum_c
\bigl[g_{(-c)}-\overline g_{(-)}\bigr]
\bigl[g_{(-c)}-\overline g_{(-)}\bigr]^{\mathsf T}.
\tag{3}
$$

This keeps correlations within each chain, the shared directions across
displacements and the fluctuating weight normalization. Probes and successive
fields are not counted as independent chains. Errors are statistical standard
errors, not 95% confidence intervals. Few crossing-bearing chains can leave
them unreliable; no resolved error is quoted for zero/one contributing chain
or a degenerate zero variance.

The optional zero-displacement estimate fits
`gamma(epsilon) = gamma(0) + c*epsilon^2` with the measured covariance. Each
leave-one-chain sample recomputes the covariance and refits, giving the intercept
jackknife error. If covariance is singular or a required fit cannot be resolved,
the program reports an unresolved extrapolation and retains the finite points.
Three points do not establish the fit form.

The report also includes chain rates, 8/16/32-record blocking checks, classical
split R-hat for coordinate/energy/score observables, paired early/late rate
differences, crossing-bearing chain counts and the largest distinct-configuration
contribution. These are diagnostics, not automatic equilibration certificates.
Weight ESS ignores autocorrelation and is labelled accordingly.

Errors exclude shared initialization bias, insufficient exploration, finite-GD
effects, MD integration error, finite volume, lattice spacing and extrapolation
form. Those require physical checks of the measurement, not NN training errors.
Near-zero sampling probabilities can hide missed regions even when the observed
jackknife error is small.

## Outputs

- `plan.json`, `native.conf`: fixed parameters, unique chain seeds, scaled
  displacements, model/source/executable hashes and binary endianness.
- Each chain: `history.csv`, `measurements.csv`, sparse `coordinates.f64`,
  `probes.i32`, one current state/RNG checkpoint and an atomic commit pointer.
- `results.md`, `results.json`, `rates.csv`: rate estimates, statistical errors,
  conditional extrapolation and unresolved checks. These can be regenerated
  using NumPy alone, without model inference or training inputs.

Coordinates have layout `[record, site, (Re(phi), Im(phi), real A)]` as float64.
Probe records have layout `[record, direction, displacement, (sector jump, GD steps)]`
as int32. Binary byte order is recorded in the plan. Text seeds are unsigned
64-bit integers and must not be passed through a floating-point parser.
Sampling checkpoints use the C++ standard library's RNG representation; exact
restart across different standard libraries is not promised.
