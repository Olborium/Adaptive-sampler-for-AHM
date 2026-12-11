# Euclidean TST in the Abelian Higgs model

A gauge-invariant neural-network sampling bias and an independent equilibrium
TST rate measurement for the classical (1+1)-dimensional Abelian Higgs model.

## Scientific description

- [Physics](./physics.md): Hamiltonian and conventions, equilibrium crossing flux,
  vacuum readout, physical probes, reweighting and measurement uncertainties.
- [Neural network](./neural_network.md): complete architecture and diagrams,
  symmetry proofs, training, validation and the sampling bias.

## Components

- [model.py](./model.py): trainable PyTorch architecture and native weight export.
- [network.h](./network.h), [network.cpp](./network.cpp): standalone C++17 inference.
- [infer.cpp](./infer.cpp): command-line inference on binary coordinate arrays.
- [Weights](./weights/T0.1_guide0.02/): native weights, PyTorch model checkpoint and
  [metadata](./weights/T0.1_guide0.02/metadata.json).
- [Training and validation](./Training%20and%20validation/README.md): fitting,
  reference data, fixed held-out evaluation and restart support.
- [TST rate](./TST%20rate/README.md): frozen-NN sampling, vacuum
  readout and statistical errors from independent measurement chains.

For rate measurement alone, use the minimal file list and NumPy-only requirements
in the [measurement instructions](./TST%20rate/README.md). PyTorch and training data
are not needed for that workflow.

## Python inference

Use Python 3.12 and [requirements.txt](./requirements.txt):

```bash
python -m pip install -r requirements.txt
python validate_nn.py
```

```python
import torch
from model import CrossingNet

saved = torch.load("weights/T0.1_guide0.02/best.pt",
                   map_location="cpu", weights_only=True)
net = CrossingNet(saved["nx"], saved["L"], saved["rms"])
net.load_state_dict(saved["model"])
net.eval()
# x: float64 tensor (batch, 256, 3), with Re(phi), Im(phi), continuous A.
# with torch.no_grad(): probability = torch.sigmoid(net(x))
```

The V1 model uses eight complex channels, nine gauge-equivariant blocks,
invariant mean/max pooling and a scalar output. Input RMS is fixed at
0.9155095461685617. The model checkpoint contains tensors and input metadata;
training-resume checkpoints additionally contain optimizer and RNG state.

## C++ inference

Only a C++17 compiler is required:

```bash
mkdir -p build
c++ -O3 -std=c++17 network.cpp infer.cpp -o build/infer
build/infer weights/T0.1_guide0.02/model.txt fields.f64
```

The input file contains native-endian float64 arrays of shape (256, 3), in the
same coordinate order as Python. Output is one logit per configuration; apply
`CrossingNetwork::sigmoid` to obtain a probability.

Simulation code can call `model.logit(state, box_length)` when `state.vars_p[0]`
contains the complex scalar and `state.vars_A[0]` contains the continuous gauge
potential. The adapter checks box length and array sizes. Flat coordinate input
uses `model.logit(coordinates)`. Neither interface requires Python.
