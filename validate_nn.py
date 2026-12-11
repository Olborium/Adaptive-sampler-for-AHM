"""Small deterministic inference check; no training or physical simulation.

Checks the saved weights, native export, C++ inference and exact architectural
symmetries. It does not validate equilibrium sampling or probability calibration.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import tempfile

import numpy as np
import torch

from model import CrossingNet

ROOT = Path(__file__).resolve().parent


def gauge_transform(x, alpha, length):
    """Validation only: rotate phi and transform the noncompact gauge field."""
    y = x.clone()
    a = length / x.shape[-2]
    phi = torch.complex(x[..., 0], x[..., 1]) * torch.polar(torch.ones_like(alpha), alpha)
    y[..., 0], y[..., 1] = phi.real, phi.imag
    y[..., 2] += (torch.roll(alpha, -1, -1) - alpha) / a
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    parser.add_argument("--output", type=Path, help="Optional JSON verification record")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(200126)
    folder = ROOT / "weights/T0.1_guide0.02"
    meta = json.loads((folder / "metadata.json").read_text())
    for name, expected in meta["sha256"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected, name
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    assert state["format"] == "AHM_NN_V1"
    model = CrossingNet(state["nx"], state["L"], state["rms"])
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    assert sum(p.numel() for p in model.parameters()) == 16169

    # Synthetic fields exercise inference, not a thermal ensemble or a rate.
    x = torch.randn(8, model.nx, 3, dtype=torch.float64) * .15
    x[..., 0] += .9
    alpha = torch.randn(8, model.nx, dtype=torch.float64) * 3
    rotated = gauge_transform(x, alpha, model.length)
    translated = torch.roll(x, 37, 1)
    inputs = torch.cat((x, rotated, translated))
    with torch.no_grad():
        prediction = model(inputs).numpy()
    np.testing.assert_allclose(prediction[8:16], prediction[:8], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(prediction[16:], prediction[:8], atol=1e-10, rtol=1e-8)

    with tempfile.TemporaryDirectory(prefix="ahm_nn_check_") as temp:
        temp = Path(temp)
        binary = temp / "infer"
        subprocess.run([args.cxx, "-O2", "-std=c++17", str(ROOT / "network.cpp"),
                        str(ROOT / "infer.cpp"), "-o", str(binary)], check=True)
        inputs.numpy().tofile(temp / "fields.f64")
        actual = np.fromstring(subprocess.check_output(
            [str(binary), str(folder / "model.txt"), str(temp / "fields.f64")], text=True), sep="\n")
        np.testing.assert_allclose(actual, prediction, atol=1e-10, rtol=1e-8)
        model.export_native(temp / "export.txt")
        assert (temp / "export.txt").read_bytes() == (folder / "model.txt").read_bytes()

        # Exercise the physics adapter without requiring any simulation source.
        adapter = temp / "adapter.cpp"
        adapter.write_text('''#include "network.h"
#include <fstream>
struct State {
    std::vector<std::vector<std::complex<double>>> vars_p;
    std::vector<std::vector<double>> vars_A;
};
int main(int argc, char **argv) {
    CrossingNetwork model(argv[1]);
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<double> x(3 * model.sites());
    while (f.read(reinterpret_cast<char *>(x.data()), x.size() * sizeof(double))) {
        State s;
        s.vars_p.resize(1); s.vars_A.resize(1);
        for (int j=0; j<model.sites(); ++j) {
            s.vars_p[0].emplace_back(x[3*j], x[3*j+1]);
            s.vars_A[0].push_back(x[3*j+2]);
        }
        if (model.logit(s, model.length()) != model.logit(x)) return 1;
        try { model.logit(s, model.length()+1); return 2; }
        catch (const std::runtime_error &) {}
        s.vars_p[0].pop_back();
        try { model.logit(s, model.length()); return 3; }
        catch (const std::runtime_error &) {}
    }
    return f.gcount() == 0 ? 0 : 4;
}
''')
        subprocess.run([args.cxx, "-O2", "-std=c++17", "-I", str(ROOT),
                        str(ROOT / "network.cpp"), str(adapter), "-o", str(temp / "adapter")], check=True)
        subprocess.run([str(temp / "adapter"), str(folder / "model.txt"),
                        str(temp / "fields.f64")], check=True)
    report = dict(status="passed", parameters=16169, synthetic_fields=len(inputs),
                  native_max_abs_logit_error=float(np.max(np.abs(actual-prediction))),
                  gauge_max_abs_logit_error=float(np.max(np.abs(prediction[8:16]-prediction[:8]))),
                  translation_max_abs_logit_error=float(np.max(np.abs(prediction[16:]-prediction[:8]))),
                  native_export_byte_identical=True, physical_state_adapter="passed",
                  checkpoint_hashes="passed", torch_version=torch.__version__,
                  numpy_version=np.__version__,
                  compiler=subprocess.check_output([args.cxx, "--version"], text=True).splitlines()[0],
                  scope="Numerical inference and symmetry only; no new physical validation.")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
