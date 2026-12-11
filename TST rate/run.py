"""Build and run independent measurement chains. No training dependencies."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def splitmix(value):
    mask = 2**64-1
    value = (value+0x9e3779b97f4a7c15) & mask
    value = ((value ^ (value >> 30))*0xbf58476d1ce4e5b9) & mask
    value = ((value ^ (value >> 27))*0x94d049bb133111eb) & mask
    return value ^ (value >> 31)


def settings(path):
    p = json.loads(path.read_text())
    expected = set(json.loads((HERE/"parameters.json").read_text()))
    if set(p) != expected:
        raise ValueError("Missing or unknown parameter keys")
    for k in ("Nx", "chains", "cycles", "stride", "md_min", "md_max", "short_min",
              "short_max", "gd_max_steps", "checkpoint_every"):
        if type(p[k]) is not int or p[k] <= 0:
            raise ValueError(f"Positive integer required: {k}")
    if p["Nx"] < 4 or p["chains"] < 4:
        raise ValueError("At least 4 lattice sites and 4 independent chains required")
    for k in ("seed", "warmup"):
        if type(p[k]) is not int or p[k] < 0:
            raise ValueError(f"Nonnegative integer required: {k}")
    if p["seed"]+p["chains"] >= 2**64 or p["warmup"]+p["cycles"] >= 2**63:
        raise ValueError("Integer parameter exceeds native format")
    if p["cycles"] % p["stride"] or p["cycles"]//p["stride"] < 2:
        raise ValueError("Production cycles must give at least two equally spaced samples")
    for k in ("T", "L", "g2", "h_over_a", "eta", "reference_temperature", "gd_step", "gd_depth"):
        if not math.isfinite(p[k]) or p[k] <= 0:
            raise ValueError(f"Positive finite parameter required: {k}")
    if not math.isfinite(p["short_probability"]) or not 0 <= p["short_probability"] <= 1 or p["gd_depth"] >= 1:
        raise ValueError("Invalid short-proposal probability or GD depth")
    if p["md_max"] < p["md_min"] or p["short_max"] < p["short_min"]:
        raise ValueError("Invalid MD step interval")
    e = p["reference_epsilons"]
    if len(e) != 3 or not all(math.isfinite(v) and v > 0 for v in e) or not e[0] > e[1] > e[2]:
        raise ValueError("Exactly three decreasing positive displacement scales required")
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "run", "analyze"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parameters", type=Path, default=HERE/"parameters.json")
    parser.add_argument("--model", type=Path, default=ROOT/"weights/T0.1_guide0.02/model.txt")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=0,
                        help="Optional runtime cap per chain invocation; zero is unlimited")
    args = parser.parse_args()
    if args.action == "analyze":
        if args.out is None:
            parser.error("--out is required")
        subprocess.run([sys.executable, str(HERE/"analyze.py"), str(args.out.resolve())], check=True)
        return
    sources = [HERE/"methods.h", HERE/"methods.cpp", HERE/"measure.cpp", ROOT/"network.h", ROOT/"network.cpp"]
    compiler = subprocess.check_output([args.cxx,"--version"],text=True)
    build_key = hashlib.sha256((compiler+str(args.cxx)+"-O3 -std=c++17"+
                                "".join(sha(s) for s in sources)).encode()).hexdigest()[:16]
    binary = HERE/"build"/("measure_"+build_key)
    binary.parent.mkdir(exist_ok=True)
    # Immutable build names prevent a new invocation from replacing a live binary.
    if not binary.exists():
        with tempfile.TemporaryDirectory(prefix="compile_",dir=binary.parent) as temp:
            candidate=Path(temp)/"measure"
            subprocess.run([args.cxx, "-O3", "-std=c++17", str(HERE/"measure.cpp"),
                            str(HERE/"methods.cpp"), str(ROOT/"network.cpp"), "-o", str(candidate)], check=True)
            try:
                os.link(candidate,binary)
            except FileExistsError:
                pass
    if args.action == "build":
        print(binary)
        return
    if args.out is None:
        parser.error("--out is required")
    if not 1 <= args.workers <= 5 or not math.isfinite(args.max_seconds) or args.max_seconds < 0:
        raise ValueError("Use 1--5 workers and a finite nonnegative runtime cap")
    p = settings(args.parameters)
    model = args.model.resolve()
    with model.open() as f:
        header = f.readline().split()
    if len(header) != 5 or header[0] != "AHM_NN_V1" or int(header[1]) != p["Nx"] or float(header[2]) != p["L"] or int(header[4]) != 16169:
        raise ValueError("Model format or lattice geometry differs from parameters")
    eps = [e*math.sqrt(p["reference_temperature"]/p["T"]) for e in p["reference_epsilons"]]
    dt = p["h_over_a"]*p["L"]/p["Nx"]
    items = ["AHM_TST_RATE_V1", p["T"], p["L"], p["Nx"], p["g2"], dt,
             p["warmup"], p["cycles"], p["stride"], p["eta"], p["md_min"], p["md_max"],
             p["short_probability"], p["short_min"], p["short_max"], p["gd_step"],
             p["gd_depth"], p["gd_max_steps"], p["checkpoint_every"], *eps]
    native = " ".join(str(v) for v in items)+"\n"
    plan = dict(parameters=p, epsilons=eps, dt=dt, probe_count=16,
                chain_seeds=[splitmix(p["seed"]+i) for i in range(p["chains"])],
                model_sha256=sha(model), executable_sha256=sha(binary),
                source_sha256={str(s.relative_to(ROOT)): sha(s) for s in sources},
                native_config=native, byteorder=sys.byteorder, readout="gauge_covariant_v1",
                compiler=compiler.splitlines()[0], acceptance="NN bias only; physical MD error monitored")
    plan["contract"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    out = args.out.resolve()
    if args.resume:
        if json.loads((out/"plan.json").read_text()) != plan or (out/"native.conf").read_text() != native:
            raise ValueError("Resume parameters, weights, code or executable changed")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Choose a new output directory or use --resume")
        out.mkdir(parents=True, exist_ok=True)
        write_json(out/"plan.json", plan)
        (out/"native.conf").write_text(native)
    # Never allow two coordinators to write the same chain set concurrently.
    lock = out/"run.lock"
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as f:
        f.write(str(os.getpid())+"\n")
    children, guard, stopping = set(), threading.Lock(), threading.Event()

    def stop(*_):
        stopping.set()
        with guard:
            for child in children:
                if child.poll() is None:
                    child.terminate()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def chain(index):
        if stopping.is_set():
            return 75
        folder = out/f"chain_{index}"
        cmd = [str(binary), "--out", str(folder), "--model", str(model),
               "--config", str(out/"native.conf"), "--contract", plan["contract"],
               "--seed", str(plan["chain_seeds"][index]), "--max-seconds", str(args.max_seconds)]
        if args.resume and (folder/"commit.txt").exists():
            cmd.append("--resume")
        with (out/f"chain_{index}.log").open("a") as log:
            with guard:
                if stopping.is_set():
                    return 75
                child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                children.add(child)
            try:
                code = child.wait()
            finally:
                with guard:
                    children.remove(child)
        print(f"chain {index}: " + ("complete" if code == 0 else "interrupted" if code == 75 else "FAILED"), flush=True)
        if code not in (0,75):
            stop()
        return code

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            codes = list(pool.map(chain, range(p["chains"])))
        status = "complete" if all(c == 0 for c in codes) else "interrupted" if all(c in (0,75) for c in codes) else "failed"
        write_json(out/"run_status.json", dict(status=status, exit_codes=codes))
    finally:
        lock.unlink()
    if status == "complete":
        subprocess.run([sys.executable, str(HERE/"analyze.py"), str(out)], check=True)
    else:
        print(f"{status}: committed data saved; inspect logs before resuming. Partial analysis is available with the analyze action.")
        sys.exit(75 if status == "interrupted" else 1)


if __name__ == "__main__":
    main()
