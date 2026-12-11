# Training and validation

This folder supplies the V1 training algorithm, final-guide labelled data and
held-out evaluation. It uses [the shared architecture](../model.py) and native
inference implementation from the parent directory.

## Essential files

| File | Purpose |
|---|---|
| [train.py](./train.py) | Fit on training records; select by validation loss; save/resume completed epochs |
| [validate.py](./validate.py) | Evaluate a frozen checkpoint on validation or test records; check native export and symmetries |
| [common.py](./common.py) | Dataset validation, checkpoint I/O and count-likelihood loss |
| [settings.json](./settings.json) | Training seed, epoch budget, batch size and optimizer parameters |
| [run.sh](./run.sh) | Portable command launcher |
| [data/guide0.02.npz](./data/guide0.02.npz) | The final guide's 1,408 labelled fields with fixed partitions |
| [data/metadata.json](./data/metadata.json) | Data provenance, hashes, format and group identifiers |

The saved [validation](./reference_validation.json) and [test](./reference_test.json)
results describe the supplied checkpoint. The test loss is 0.2571473298 and
detected-hit AUC is 0.8527512060. [Verification](./verification.json) records
fitting, resume, partition-isolation and export checks.

Install [the parent requirements](../requirements.txt). A C++17 compiler is needed
for validation's Python/C++ comparison. No compiled programs are shipped.

## Training algorithm

1. Load coordinates, crossing counts K, fixed probe counts M = 16 and supplied
   partitions. Reject invalid counts, nonfinite coordinates and configuration or
   source-group overlap across partitions. Do not reshuffle partition membership.
2. Initialize the V1 model. Fresh training computes scalar RMS and the constant
   output-probability baseline from training records only. A warm start keeps the
   checkpoint's normalization and weights and starts a new optimizer.
3. Shuffle training records within each epoch. Minimize the negative binomial
   log likelihood per probe, without positive-class rebalancing:

   $$
   \mathcal L = -\frac{\sum_i[K_i\log p_i+(M_i-K_i)\log(1-p_i)]}{\sum_i M_i}.
   \tag{1}
   $$

   Stable softplus expressions evaluate this loss from logits. Use AdamW with
   learning rate 0.001, betas (0.9, 0.999), epsilon 1e-8 and weight decay 1e-4
   except on parameters whose names end in `bias`, where it is zero. Clip the
   total gradient norm at 1.0; use float64, batches of 64 and at most five CPU
   threads. These are the default fitting parameters.
4. Measure validation loss after each epoch, retaining the model with the lowest
   loss. Stop after 20 epochs without improvement or the fixed 100-epoch budget.
   The test partition does not enter the loss, normalization, baseline, stopping
   rule or model selection. 
5. Save the selected checkpoint and export V1 native weights. Evaluate the frozen
   selection separately; a good validation score is not evidence of equilibrium
   sampling or complete coverage of physical crossing configurations.

## Commands

Run from this folder; use `PYTHON=/path/to/python` and `CXX=/path/to/compiler` if
needed. Relative output paths are relative to your current working directory.

```bash
# Fresh model trained on the packaged data:
bash run.sh train --out runs/new_fit

# Resume from its last fully saved epoch (same data/settings/source):
bash run.sh train --out runs/new_fit --resume

# Start a separate fine-tune from the published final model:
bash run.sh train --out runs/fine_tune \
  --warm-start ../weights/T0.1_guide0.02/best.pt

# Reproduce the published model's held-out evaluation (no training):
bash run.sh validate --partition validation --out runs/published_validation.json
bash run.sh validate --partition test --out runs/published_test.json

# Evaluate your selected model:
bash run.sh validate --checkpoint runs/new_fit/best.pt \
  --partition validation --out runs/new_fit/validation.json
```

Use `--config` for a separate settings file, `--data` for another compatible
dataset, or `--epochs` to override the total epoch limit. Only that limit may
change on resume; data, training settings and implementation hashes must match.
Warm starting and resuming are mutually exclusive. A warm start may transfer a
model to a different guide or readout target, but geometry must agree and the
new target remains explicitly recorded in output provenance.

`latest.pt` atomically records the current model, optimizer, RNG, best model and
history together. Ctrl-C or termination requests finish the current epoch before
stopping. A hard interruption loses only the unfinished epoch. `best.pt` and
`model.txt` are generated from the retained best weights when training exits;
resume can regenerate them after a hard interruption. Training never overwrites
the published weights and refuses a nonempty output unless `--resume` is used.

## What validation establishes

The evaluator reports held-out count likelihood, detected-hit AUC and ten
descriptive calibration bins. AUC distinguishes configurations with at least one
detected crossing from those with none; it is not a per-probe classifier AUC.
It also compiles the C++ evaluator in a temporary directory and checks its logits
against Python, gauge-transformed inputs and lattice translations on up to 16
held-out fields. No physical GD or thermal simulation runs in this command.

Validation is used for selecting a model. Test results should be examined only
after selection. Repeated evaluation of the fixed test partition does not create new independent
evidence.
Correlations among fields preclude interpreting all probes as independent
binomial trials for error bars. No equilibrium, warm-up or TST-rate validation is
claimed by this component.

## Reference data and scope

The dataset contains 942 training, 234 validation and 232 test fields at
T = 0.1, L = 12.5, Nx = 256, guide = 0.02 and M = 16. Coordinates, counts,
configuration IDs and source-group IDs have fixed partitions. The loader rejects
configuration or group overlap between partitions; this does not by itself
establish statistical independence. File hashes and format are recorded in
[data/metadata.json](./data/metadata.json).

`training_reference_v1` identifies the supplied labels for training and held-out
evaluation. Full-corpus agreement with the operational vacuum classifier has
not been established. `gauge_covariant_finite_depth` identifies labels produced
with that classifier. Keep a single consistent label convention in each dataset;
the tools record it in fitted checkpoints and evaluation results. Neither a
small training loss nor test AUC establishes physical rate accuracy.

The supplied checkpoint supports inference and evaluation. Fresh training or
fine-tuning produces a new fit, not a bitwise reconstruction of that checkpoint.
New physical labels and rate checks require the physical measurement routines.
CPU libraries and compilers can affect numerical reproducibility; a seed alone
is not a cross-platform bitwise guarantee.
