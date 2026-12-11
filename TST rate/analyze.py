"""Rate and statistical errors from committed measurement records only."""
from pathlib import Path
import argparse
import hashlib
import io
import json

import numpy as np


def read_prefix(path, count):
    with path.open("rb") as stream:
        value = stream.read(count)
    if len(value) != count:
        raise ValueError(f"Truncated committed file: {path}")
    return value


def load_chain(folder, plan):
    tokens = (folder/"commit.txt").read_text().split()
    if len(tokens) != 10 or tokens[0] != "AHM_TST_RATE_V1" or tokens[1] != plan["contract"]:
        raise ValueError("Invalid measurement commit")
    cycle, records = map(int, tokens[2:4])
    sizes = list(map(int, tokens[4:8]))
    p = plan["parameters"]
    if cycle < 0 or cycle > p["warmup"]+p["cycles"] or records != max(0,cycle-p["warmup"])//p["stride"]:
        raise ValueError("Invalid cycle/sample counts")
    names = ["history.csv", "measurements.csv", "coordinates.f64", "probes.i32"]
    payload = [read_prefix(folder/name, n) for name, n in zip(names, sizes)]
    history = np.genfromtxt(io.BytesIO(payload[0]), delimiter=",", names=True, ndmin=1)
    if len(history) != cycle or not np.array_equal(history["cycle"], np.arange(1,cycle+1)):
        raise ValueError("Incomplete chronological history")
    for key in history.dtype.names:
        if not np.isfinite(history[key]).all():
            raise ValueError("Nonfinite history")
    if not records:
        return dict(records=0,cycle=cycle,history=history)
    dtype = [(k,t) for k,t in zip(
        ["record","cycle","epsilon","K","abs_sum","signed_sum","W","score","energy","rho2","minrho","sector","gd_steps","max_endpoint_steps","probe_seed"],
        ["i8","i8","f8","i8","i8","i8","f8","f8","f8","f8","f8","i8","i8","i8","u8"])]
    table = np.genfromtxt(io.BytesIO(payload[1]), delimiter=",", names=True, dtype=dtype, ndmin=1)
    if len(table) != records*3:
        raise ValueError("Incomplete measurement table")
    table = table.reshape(records,3)
    if not np.array_equal(table["record"], np.repeat(np.arange(records)[:,None],3,axis=1)) or not np.allclose(table["epsilon"],plan["epsilons"],rtol=1e-14,atol=0):
        raise ValueError("Changed measurement ordering or displacement")
    expected_cycles = p["warmup"]+p["stride"]*np.arange(1,records+1)
    if not np.all(table["cycle"] == expected_cycles[:,None]):
        raise ValueError("Changed sampling cadence")
    for key in table.dtype.names:
        if table.dtype[key].kind == "f" and not np.isfinite(table[key]).all():
            raise ValueError("Nonfinite measurement")
    for key in ("W","score","probe_seed","sector"):
        if not np.all(table[key] == table[key][:,:1]):
            raise ValueError("Displacements do not share the same field/probe seed")
    if not np.all((table["K"] >= 0) & (table["K"] <= 16)):
        raise ValueError("Invalid crossing counts")
    endian = "<" if plan["byteorder"] == "little" else ">"
    coordinates = np.frombuffer(payload[2], dtype=endian+"f8")
    probes = np.frombuffer(payload[3], dtype=endian+"i4")
    if len(coordinates) != records*p["Nx"]*3 or len(probes) != records*16*3*2:
        raise ValueError("Binary output size mismatch")
    coordinates = coordinates.reshape(records,p["Nx"],3)
    probes = probes.reshape(records,16,3,2)
    jump = probes[:,:,:,0].astype(np.int64)
    if not np.isfinite(coordinates).all() or not np.array_equal((jump!=0).sum(1),table["K"]) or not np.array_equal(np.abs(jump).sum(1),table["abs_sum"]) or not np.array_equal(jump.sum(1),table["signed_sum"]):
        raise ValueError("Probe data do not reproduce measured counts")
    if not np.array_equal(probes[:,:,:,1].max(1),table["max_endpoint_steps"]):
        raise ValueError("Probe GD-step record mismatch")
    return dict(records=records,cycle=cycle,history=history,table=table,
                coordinate_ids=[hashlib.sha256(row.tobytes()).hexdigest() for row in coordinates])


def ratio(numerators, denominators):
    """Delete-one-independent-chain jackknife of the self-normalized ratio."""
    a,b = np.asarray(numerators),np.asarray(denominators)
    n = len(b)
    total = b.sum()
    mean = a.sum(0)/total
    leave = (a.sum(0)-a)/(total-b)[:,None]
    centered = leave-leave.mean(0)
    cov = (n-1)/n*(centered.T@centered)
    return mean,cov,leave


def fit_intercept(mean,covariance,eps):
    eigen = np.linalg.eigvalsh(covariance)
    if eigen[-1] <= 0 or eigen[0] <= eigen[-1]*1e-10:
        return None
    design = np.column_stack((np.ones(3),np.asarray(eps)**2))
    weighted = np.linalg.solve(covariance,design)
    normal = design.T@weighted
    if np.linalg.cond(normal) > 1e16:
        return None
    beta = np.linalg.solve(normal,weighted.T@mean)
    return float(beta[0])


def split_rhat(arrays):
    n = min(map(len,arrays))//2
    if n < 4:
        return None
    parts = np.array([a for x in arrays for a in (x[:n],x[-n:])])
    within = np.var(parts,axis=1,ddof=1).mean()
    if within <= 0:
        return None
    between = n*np.var(parts.mean(1),ddof=1)
    return float(max(1.,np.sqrt(((n-1)*within+between)/(n*within))))


def analyze(chains, plan):
    p = plan["parameters"];eps=np.asarray(plan["epsilons"])
    flags = []
    complete = all(c["cycle"] == p["warmup"]+p["cycles"] for c in chains)
    if not complete:
        flags.append("Partial campaign: these are provisional committed records")
    if any(c["records"] == 0 for c in chains):
        return dict(status="insufficient data",flags=flags+["At least one chain has no measured fields"],complete=complete)
    shift = max(float(np.max(-c["table"]["W"][:,0])) for c in chains)
    weights = [np.exp(-c["table"]["W"][:,0]-shift) for c in chains]
    values = [c["table"]["abs_sum"]/16/eps[None,:]/p["L"] for c in chains]
    contributions = [w[:,None]*v for w,v in zip(weights,values)]
    a = np.array([x.sum(0) for x in contributions]);b=np.array([w.sum() for w in weights])
    mean,cov,leave = ratio(a,b)
    hits = sum(c["table"]["K"].sum(0) for c in chains)
    hit_chains = sum((c["table"]["K"].sum(0)>0).astype(int) for c in chains)
    se = np.sqrt(np.maximum(0,np.diag(cov)))
    reported_se = [float(se[e]) if hit_chains[e] >= 2 and se[e] > 0 else None for e in range(3)]
    for e,n in enumerate(hit_chains):
        if n < 4:
            flags.append(f"Displacement {eps[e]:.6g}: only {n} crossing-bearing chains; uncertainty is poorly resolved")
    if any(v is None for v in reported_se):
        flags.append("Zero/one crossing-bearing chain or degenerate variance: no resolved statistical error")
    blocks = []
    for width in (8,16,32):
        aa,bb=[],[]
        for x,w in zip(contributions,weights):
            for start in range(0,len(w),width):
                aa.append(x[start:start+width].sum(0));bb.append(w[start:start+width].sum())
        if len(bb) >= 2:
            _,bc,_=ratio(aa,bb)
            blocks.append(dict(records_per_block=width,blocks=len(bb),
                diagnostic_se=[float(v) if hit_chains[e]>=2 else None for e,v in enumerate(np.sqrt(np.maximum(0,np.diag(bc))))]))
    for small,large in zip(blocks,blocks[1:]):
        if any(x is not None and y is not None and x>0 and abs(y/x-1)>.2
               for x,y in zip(small["diagnostic_se"],large["diagnostic_se"])):
            flags.append("Block errors change by more than 20% when block size doubles; correlation check unresolved")
            break
    production = [c["history"][c["history"]["cycle"]>p["warmup"]] for c in chains]
    rhats = {key:split_rhat([h[key] for h in production]) for key in ("energy","rho2","minrho","W","score")}
    for key,r in rhats.items():
        if r is None or r > 1.01:
            flags.append(f"{key}: split R-hat unresolved or above 1.01")
    # Paired early/late rate comparison within the retained measurement interval.
    halves=[]
    for half in (0,1):
        aa,bb=[],[]
        for x,w in zip(contributions,weights):
            middle=len(w)//2;s=slice(0,middle) if half==0 else slice(middle,None)
            aa.append(x[s].sum(0));bb.append(w[s].sum())
        halves.append(ratio(aa,bb))
    differences=halves[1][2]-halves[0][2]
    centered=differences-differences.mean(0)
    difference_se=np.sqrt((len(chains)-1)/len(chains)*np.sum(centered**2,axis=0))
    difference=halves[1][0]-halves[0][0]
    if np.any(np.abs(difference)>2*difference_se):
        flags.append("Early/late retained rates differ by more than two paired chain SEs")
    distinct={}
    for c,x in zip(chains,contributions):
        for key,y in zip(c["coordinate_ids"],x):
            distinct[key]=distinct.get(key,np.zeros(3))+y
    total=a.sum(0);largest=np.max(list(distinct.values()),axis=0)
    shares=[float(largest[e]/total[e]) if total[e]>0 else None for e in range(3)]
    if any(v is not None and v>.2 for v in shares):
        flags.append("A distinct configuration supplies more than 20% of a rate numerator")
    extrapolation=dict(status="unresolved",intercept=None,statistical_se=None,
        convention="Correlated fit rate(epsilon)=intercept+slope*epsilon^2; covariance refitted in each delete-one-chain sample")
    if all(v is not None for v in reported_se):
        intercept=fit_intercept(mean,cov,eps)
        estimates=[]
        for i in range(len(chains)):
            mask=np.arange(len(chains))!=i
            ym,cm,_=ratio(a[mask],b[mask])
            estimates.append(fit_intercept(ym,cm,eps))
        if intercept is not None and all(v is not None for v in estimates):
            estimates=np.array(estimates)
            error=float(np.sqrt((len(chains)-1)/len(chains)*np.sum((estimates-estimates.mean())**2)))
            extrapolation.update(status="conditional extrapolation",intercept=intercept,statistical_se=error)
            if intercept <= 0:
                flags.append("Extrapolated intercept is nonpositive; no positive rate resolved")
    if extrapolation["intercept"] is None:
        flags.append("Zero-displacement fit unresolved; retain finite-displacement estimates")
    max_delta=max(float(np.max(np.abs(h["delta_H_over_T"]))) for h in production)
    max_gauss=max(float(np.max(np.abs(h["gauss_trial"]))) for h in production)
    if max_delta > 1e-3:
        flags.append("Maximum production |Delta H/T| exceeds 1e-3; assess the omitted physical-energy acceptance correction")
    if max_gauss > 1e-8:
        flags.append("Production Gauss residual exceeds 1e-8")
    return dict(status="measurement estimate with unresolved checks" if flags else "measurement estimate; equilibrium still requires assessment",
        complete=complete,flags=flags,epsilons=eps.tolist(),rate_per_length=mean.tolist(),statistical_se=reported_se,
        chain_covariance=cov.tolist(),crossing_probes=hits.astype(int).tolist(),crossing_chains=hit_chains.astype(int).tolist(),
        chain_rates=(a/b[:,None]).tolist(),chain_records=[c["records"] for c in chains],
        largest_distinct_field_numerator_share=shares,blocking=blocks,split_rhat=rhats,
        late_minus_early=difference.tolist(),late_minus_early_se=[float(v) if hit_chains[e]>=2 else None for e,v in enumerate(difference_se)],
        max_production_abs_delta_H_over_T=max_delta,max_production_gauss=max_gauss,
        acceptance_by_chain=[float(h["accepted"].mean()) for h in production],
        inverse_weight_ess_fraction=float(sum(w.sum() for w in weights)**2/(sum(len(w) for w in weights)*sum((w*w).sum() for w in weights))),
        extrapolation=extrapolation,
        uncertainty_scope="Statistical errors use independent measurement-chain jackknifes only. Blocking is diagnostic; weight ESS ignores autocorrelation. No training or validation data enter. Errors exclude equilibration bias, missed regions, finite GD, MD integration, volume/lattice effects and extrapolation-form uncertainty.")


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("folder",type=Path)
    args=parser.parse_args();folder=args.folder.resolve()
    if (folder/"run.lock").exists():
        raise RuntimeError("Stop the coordinator before analyzing committed output")
    plan=json.loads((folder/"plan.json").read_text())
    if plan["readout"] != "gauge_covariant_v1":
        raise ValueError("Unsupported vacuum-readout format")
    for i in range(plan["parameters"]["chains"]):
        if not (folder/f"chain_{i}/commit.txt").exists():
            raise RuntimeError(f"Chain {i} has no committed state yet")
    chains=[load_chain(folder/f"chain_{i}",plan) for i in range(plan["parameters"]["chains"])]
    result=analyze(chains,plan)
    (folder/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    lines=["# TST rate measurement", "", f"Status: {result['status']}", "",
           "Rates count both crossing directions, per unit length. The NN is frozen.", ""]
    if "rate_per_length" in result:
        lines += ["| Displacement | Rate per length | Statistical SE | Crossing probes |", "|---:|---:|---:|---:|"]
        csv=["epsilon,rate_per_length,statistical_se,crossing_probes"]
        for e,r,s,k in zip(result['epsilons'],result['rate_per_length'],result['statistical_se'],result['crossing_probes']):
            lines.append(f"| {e:.8g} | {r:.8g} | {s:.3g} | {k} |" if s is not None else f"| {e:.8g} | {r:.8g} | unresolved | {k} |")
            csv.append(f"{e:.17g},{r:.17g},{'' if s is None else format(s,'.17g')},{k}")
        (folder/"rates.csv").write_text("\n".join(csv)+"\n")
        fit=result['extrapolation']
        lines += ["",f"Zero-displacement fit: {fit['status']}."]
        if fit['intercept'] is not None:
            lines += [f"Conditional intercept: {fit['intercept']:.8g} ± {fit['statistical_se']:.3g} (statistical SE)."]
        lines += ["",result['uncertainty_scope'],"","A nonsignificant early/late difference does not prove adequate warm-up. Three displacements do not establish the extrapolation law."]
    lines += ["", "## Checks", ""]+["- "+s for s in result['flags']]
    (folder/"results.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines[:14]))


if __name__=="__main__":
    main()
