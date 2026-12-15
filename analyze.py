#!/usr/bin/env python3
"""Physical rates and chain-jackknife errors from completed measurement runs.

python analyze.py Out/run_ID
python analyze.py Out                 # Pool compatible complete runs by T.
Requires NumPy only. No training/validation data, NN evaluation or simulation.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import shlex
import time

import numpy as np


def prefix(path, count):
    with path.open('rb') as f:
        value=f.read(count)
    if len(value)!=count:raise ValueError(f'Truncated committed file: {path}')
    return value


def load_chain(folder, plan, index):
    token=(folder/'commit.txt').read_text().split()
    if len(token)!=10 or token[:2]!=['AHM_TST_RATE_V1',plan['contract']]:
        raise ValueError(f'Invalid commit: {folder}')
    cycle,records=map(int,token[2:4]);sizes=list(map(int,token[4:8]));p=plan['parameters']
    if min(sizes)<0 or cycle!=p['warmup']+p['cycles'] or records!=p['M']:
        raise ValueError(f'Incomplete chain: {folder}; finish/resume before pooling')
    state=json.loads((folder/'state.json').read_text())
    if state['status']!='complete' or state['cycle']!=cycle or state['records']!=records:
        raise ValueError(f'Chain completion record disagrees: {folder}')
    if token[8]!=f'checkpoint_{cycle}.txt':raise ValueError('Invalid checkpoint filename')
    with (folder/token[8]).open() as f:header=shlex.split(f.readline())
    if header!=['AHM_TST_RATE_V1',plan['contract'],str(cycle),str(records),str(plan['chain_seeds'][index]),str(p['Nx'])]:
        raise ValueError('Checkpoint seed/geometry/commit mismatch')
    names=['history.csv','measurements.csv','coordinates.f64','probes.i32']
    if any((folder/name).stat().st_size!=size for name,size in zip(names,sizes)):
        raise ValueError('Completed output has a truncated or uncommitted tail')
    h=np.genfromtxt(io.BytesIO(prefix(folder/names[0],sizes[0])),delimiter=',',skip_header=1,
        usecols=(0,1,4,5,6),dtype=[('cycle','i8'),('accepted','i8'),('energy','f8'),('delta','f8'),('gauss','f8')],ndmin=1)
    if len(h)!=cycle or not np.array_equal(h['cycle'],np.arange(1,cycle+1)):
        raise ValueError('Incomplete HMC history')
    if not np.isin(h['accepted'],[0,1]).all() or any(not np.isfinite(h[k]).all() for k in ['energy','delta','gauss']):
        raise ValueError('Invalid HMC diagnostics')
    prod=h[h['cycle']>p['warmup']]
    before=prod['energy']-prod['accepted']*prod['delta']*p['T']
    diagnostic=dict(acceptance=float(prod['accepted'].mean()),max_abs_delta_H_over_T=float(abs(prod['delta']).max()),
        max_relative_MD_error=float(np.max(abs(prod['delta']*p['T'])/np.maximum(1.,abs(before)))),max_Gauss=float(prod['gauss'].max()))
    dtype=[(k,t) for k,t in zip(
        ['record','cycle','epsilon','K','abs_sum','signed_sum','W','score','energy','rho2','minrho','sector','gd_steps','max_endpoint_steps','probe_seed'],
        ['i8','i8','f8','i8','i8','i8','f8','f8','f8','f8','f8','i8','i8','i8','u8'])]
    table=np.genfromtxt(io.BytesIO(prefix(folder/names[1],sizes[1])),delimiter=',',names=True,dtype=dtype,ndmin=1)
    if len(table)!=records*3:raise ValueError('Incomplete displacement table')
    table=table.reshape(records,3)
    if not np.array_equal(table['record'],np.repeat(np.arange(records)[:,None],3,axis=1)):
        raise ValueError('Invalid measurement record order')
    if not np.all(table['cycle']==(p['warmup']+p['stride']*np.arange(1,records+1))[:,None]):
        raise ValueError('Measurement cadence differs from plan')
    np.testing.assert_allclose(table['epsilon'],np.broadcast_to(plan['epsilons'],(records,3)),rtol=1e-14,atol=0)
    for key in table.dtype.names:
        if table.dtype[key].kind=='f' and not np.isfinite(table[key]).all():raise ValueError('Nonfinite measurement')
    for key in ['W','score','probe_seed','sector']:
        if not np.all(table[key]==table[key][:,:1]):raise ValueError('Displacements do not share one field/probe stream')
    if np.any(table['score']<0) or np.any(table['score']>1):raise ValueError('Invalid score')
    np.testing.assert_allclose(table['W'],np.log(p['eta']+table['score']),rtol=1e-12,atol=1e-12)
    if sizes[2]!=records*p['Nx']*3*8 or sizes[3]!=records*16*3*2*4:raise ValueError('Invalid binary measurement size')
    coordinates=np.frombuffer(prefix(folder/names[2],sizes[2]),dtype='<f8').reshape(records,p['Nx'],3)
    probes=np.frombuffer(prefix(folder/names[3],sizes[3]),dtype='<i4').reshape(records,16,3,2)
    if not np.isfinite(coordinates).all():raise ValueError('Nonfinite saved coordinates')
    jumps=probes[:,:,:,0].astype(np.int64)
    for actual,expected in [(np.abs(jumps).sum(1),table['abs_sum']),((jumps!=0).sum(1),table['K']),
                            (jumps.sum(1),table['signed_sum']),(probes[:,:,:,1].max(1),table['max_endpoint_steps'])]:
        if not np.array_equal(actual,expected):raise ValueError('Saved probes do not reproduce table')
    if np.any(probes[:,:,:,1]<=0) or np.any(probes[:,:,:,1]>p['gd_max_steps']):raise ValueError('Invalid GD steps')
    return dict(table=table,coordinate_ids=[hashlib.sha256(x.tobytes()).hexdigest() for x in coordinates],
                seed=plan['chain_seeds'][index],group=plan['initial_groups'][index],folder=str(folder),diagnostics=diagnostic)


def ratio(a,b):
    """Independent-chain jackknife of the pooled self-normalized ratio."""
    n=len(b);A=a.sum(0);B=b.sum();mean=A/B
    if n<2:return mean,None,None
    leave=(A-a)/(B-b)[:,None];center=leave-leave.mean(0)
    return mean,(n-1)/n*(center.T@center),leave


def fit(mean,covariance,eps,power=2):
    if power not in (1,2):raise ValueError('Displacement power must be 1 or 2')
    if covariance is None:return None
    scale=np.max(np.diag(covariance))
    if not np.isfinite(scale) or scale<=0:return None
    c=covariance/scale;ev=np.linalg.eigvalsh(c)
    if ev[-1]<=0 or ev[0]<=ev[-1]*1e-10:return None
    design=np.column_stack((np.ones(3),(eps/eps[0])**power))
    lower=np.linalg.cholesky(c);x=np.linalg.solve(lower,design);y=np.linalg.solve(lower,mean)
    normal=x.T@x
    if np.linalg.cond(normal)>1e14:return None
    beta=np.linalg.solve(normal,x.T@y);residual=y-x@beta
    return dict(intercept=float(beta[0]),slope=float(beta[1]/eps[0]**power),chi2_1dof=float(residual@residual/scale))


def extrapolate(a,b,eps,positive,power=2):
    """Refit the correlated intercept after each whole-chain deletion."""
    n=len(b);mean,cov,_=ratio(a,b)
    result=dict(status='unresolved',intercept=None,statistical_se=None,slope=None,chi2_1dof=None)
    if n<5 or cov is None or np.any(positive<2) or np.any(np.diag(cov)<=0):return result
    full=fit(mean,cov,eps,power);fits=[]
    if full is None:return result
    for i in range(n):
        keep=np.arange(n)!=i;ym,cm,_=ratio(a[keep],b[keep]);f=fit(ym,cm,eps,power)
        if f is None:return result
        fits.append(f['intercept'])
    fits=np.asarray(fits);err=float(np.sqrt((n-1)/n*np.sum((fits-fits.mean())**2)))
    if err>0 and np.isfinite(err):
        result.update(full,statistical_se=err,status='conditional '+('linear' if power==1 else 'quadratic')+' extrapolation',
                      nominal_p_1dof=math.erfc(math.sqrt(max(0.,full['chi2_1dof'])/2)),
                      displacement_power=power,jackknife_intercepts=fits.tolist())
    return result


def estimate(chains,plan,fit_power=2):
    p=plan['parameters'];eps=np.asarray(plan['epsilons']);n=len(chains)
    # eta is a constant scale that cancels in each weighted ratio.
    weights=[np.exp(np.log(p['eta'])-c['table']['W'][:,0]) for c in chains]
    contributions=[w[:,None]*c['table']['abs_sum']/16/(p['L']*eps) for c,w in zip(chains,weights)]
    a=np.array([x.sum(0) for x in contributions]);b=np.array([w.sum() for w in weights])
    mean,cov,leave=ratio(a,b)
    hits=np.sum([c['table']['K'].sum(0) for c in chains],axis=0)
    positive=np.sum([c['table']['K'].sum(0)>0 for c in chains],axis=0)
    se=[float(np.sqrt(cov[j,j])) if cov is not None and positive[j]>=2 and cov[j,j]>0 else None for j in range(3)]
    flags=[]
    if any(c['diagnostics']['max_abs_delta_H_over_T']>1e-3 for c in chains):
        flags.append('Maximum production |deltaH|/T exceeds 1e-3; the existing bias-only acceptance approximation is retained.')
    if any(c['diagnostics']['max_Gauss']>1e-8 for c in chains):flags.append('Production Gauss residual exceeds 1e-8.')
    if any(v is None for v in se):flags.append('Insufficient crossing-bearing chains/variance: some statistical errors are unresolved.')
    if np.any(positive<4):flags.append('Fewer than four crossing-bearing chains at one or more displacements.')
    extrapolation=extrapolate(a,b,eps,positive,fit_power)
    if extrapolation['intercept'] is None:flags.append('Zero-displacement fit unresolved: retain the finite-displacement estimates.')
    elif extrapolation['intercept']<=0:flags.append('The extrapolated intercept is nonpositive; no positive rate is resolved.')
    if extrapolation['intercept'] is not None and extrapolation['chi2_1dof']>3.841458820694124:
        flags.append(('Linear' if fit_power==1 else 'Quadratic')+' fit chi-square exceeds the nominal 5% threshold (1 dof, estimated covariance); statistical SE excludes extrapolation-form uncertainty.')
    distinct={}
    for chain,x in zip(chains,contributions):
        for key,value in zip(chain['coordinate_ids'],x):distinct[key]=distinct.get(key,np.zeros(3))+value
    total=a.sum(0);largest=np.max(list(distinct.values()),axis=0)
    shares=[float(largest[j]/total[j]) if total[j]>0 else None for j in range(3)]
    if any(s is not None and s>.2 for s in shares):flags.append('A distinct configuration supplies more than 20% of a rate numerator.')
    drift=None
    if n>=2 and all(len(c['table'])>=2 for c in chains):
        halves=[]
        for half in range(2):
            aa=[];bb=[]
            for x,w in zip(contributions,weights):
                mid=len(w)//2;idx=slice(0,mid) if half==0 else slice(mid,None);aa.append(x[idx].sum(0));bb.append(w[idx].sum())
            halves.append(ratio(np.array(aa),np.array(bb)))
        delta=halves[1][0]-halves[0][0];ll=halves[1][2]-halves[0][2]
        err=np.sqrt((n-1)/n*np.sum((ll-ll.mean(0))**2,axis=0))
        drift=dict(early_rate=halves[0][0].tolist(),late_rate=halves[1][0].tolist(),
                   late_minus_early=delta.tolist(),paired_chain_se=err.tolist())
        if np.any(abs(delta)>2*err):flags.append('A late-minus-early rate differs by more than two paired chain SEs; assess warm-up/mixing.')
    initial_groups={};initial_difference=None
    for group in sorted({c['group'] for c in chains}):
        ids=np.array([i for i,c in enumerate(chains) if c['group']==group]);gm,gc,_=ratio(a[ids],b[ids])
        gp=np.sum([chains[i]['table']['K'].sum(0)>0 for i in ids],axis=0)
        initial_groups[group]=dict(chains=len(ids),rate_per_length=gm.tolist(),
            statistical_se=[float(np.sqrt(gc[j,j])) if gc is not None and gp[j]>=2 and gc[j,j]>0 else None for j in range(3)],
            extrapolation=extrapolate(a[ids],b[ids],eps,gp,fit_power))
    if all(g in initial_groups for g in ('ordinary','high')):
        ordinary,high=(initial_groups[g] for g in ('ordinary','high'))
        difference=np.array(high['rate_per_length'])-ordinary['rate_per_length']
        error=[float(np.hypot(x,y)) if x is not None and y is not None else None
               for x,y in zip(ordinary['statistical_se'],high['statistical_se'])]
        initial_difference=dict(high_minus_ordinary=difference.tolist(),statistical_se=error,
            scope='Independent starting-group contrasts conditional on the fixed initial bank; nominal two-SE flags are not multiple-testing corrected.')
        if any(e is not None and abs(v)>2*e for v,e in zip(difference,error)):
            flags.append('Starting ensembles differ by more than two SEs at a displacement; assess initialization dependence.')
        lo,hi=ordinary['extrapolation'],high['extrapolation']
        if all(v['intercept'] is not None for v in (lo,hi)):
            delta=hi['intercept']-lo['intercept'];err=float(np.hypot(lo['statistical_se'],hi['statistical_se']))
            initial_difference['zero_displacement']=dict(high_minus_ordinary=delta,statistical_se=err)
            if abs(delta)>2*err:
                flags.append('Starting ensembles have extrapolated rates differing by more than two SEs; this nominal contrast also depends on the extrapolation model.')
    return dict(physical={k:p[k] for k in ['T','L','Nx','g2']},chains=n,
        measurements=sum(len(c['table']) for c in chains),epsilons=eps.tolist(),rate_per_length=mean.tolist(),statistical_se=se,
        covariance_of_mean=cov.tolist() if cov is not None else None,crossing_probes=hits.astype(int).tolist(),
        crossing_chains=positive.astype(int).tolist(),extrapolation=extrapolation,late_window_check=drift,
        initial_groups=initial_groups,initial_group_difference=initial_difference,
        largest_distinct_field_numerator_share=shares,
        numerical_diagnostics=[c['diagnostics'] for c in chains],
        weight_only_ess=float(sum(w.sum() for w in weights)**2/sum(np.dot(w,w) for w in weights)),flags=flags,
        uncertainty_scope='Whole independent measurement chains only; covariance and fit recomputed after every deletion. No training/validation uncertainty is used. Errors exclude thermalisation, MD, GD, finite-volume/lattice and extrapolation-form systematics.')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('folder',type=Path)
    ap.add_argument('--progress-every',type=int,default=100,help='Report progress every N chains; 0 disables it')
    ap.add_argument('--compare-fits',action='store_true',help='Also fit a linear correction; save the paired comparison separately')
    args=ap.parse_args();root=args.folder.resolve();started=time.monotonic()
    if args.progress_every<0:ap.error('--progress-every must be nonnegative')
    folders=[root] if (root/'plan.json').exists() else sorted(p for p in root.glob('run_*') if p.is_dir())
    if not folders:ap.error('No measurement runs found')
    groups=defaultdict(list)
    for folder in folders:
        if not (folder/'plan.json').is_file():raise ValueError(f'Missing run plan: {folder}')
        if (folder/'run.lock').exists():raise ValueError(f'Run is active/locked: {folder}')
        status=dict(line.split('\t',1) for line in (folder/'status.txt').read_text().splitlines())
        if status['status']!='complete':raise ValueError(f'Run is not complete: {folder}; resume it before pooling')
        plan=json.loads((folder/'plan.json').read_text())
        if plan['format']!='AHM_LARGE_RATE_V1' or plan['readout']!='gauge_covariant_v1' or plan['byteorder']!='little':raise ValueError('Unsupported measurement format')
        if len(plan['chain_seeds'])!=plan['parameters']['chains']:raise ValueError('Chain-count mismatch')
        if (int(status['completed_chains'])!=plan['parameters']['chains'] or
            int(status['requested_chains'])!=plan['parameters']['chains']):raise ValueError('Run completion counts disagree with plan')
        if len(plan['initial_groups'])!=plan['parameters']['chains'] or not set(plan['initial_groups'])<=set(['ordinary','high']):
            raise ValueError('Invalid initial-group metadata')
        key=json.dumps({**{k:v for k,v in plan['parameters'].items() if k not in ['seed','chains']},
            'epsilons':plan['epsilons'],'model':plan['model_fnv64'],'bank':plan['bank_fnv64'],
            'source':plan['source_fnv64'],'acceptance':plan['acceptance']},sort_keys=True)
        groups[key].append((folder,plan))
    results=[];comparisons=[]
    for group_index,runs in enumerate(sorted(groups.values(),key=lambda runs:runs[0][1]['parameters']['T'])):
        chains=[];seeds=set();plan=runs[0][1]
        expected=sum(v['parameters']['chains'] for _,v in runs)
        print(f"T={plan['parameters']['T']:g}: validating {len(runs)} runs, {expected} chains",flush=True)
        for folder,run_plan in runs:
            for i,seed in enumerate(run_plan['chain_seeds']):
                if seed in seeds:raise ValueError(f'Duplicate/overlapping sampling stream: {seed}')
                seeds.add(seed);chains.append(load_chain(folder/f'chain_{i}',run_plan,i))
                if args.progress_every and len(chains)%args.progress_every==0:
                    print(f"  {len(chains)}/{expected} chains checked; elapsed {time.monotonic()-started:.1f}s",flush=True)
        result=estimate(chains,plan);result['runs']=[str(folder) for folder,_ in runs]
        result['protocol']={k:v for k,v in plan.items() if k not in ['chain_seeds','initial_bank_indices','initial_groups','contract']}
        result['protocol']['parameters']={k:v for k,v in plan['parameters'].items() if k not in ['seed','chains']}
        result['sampling_seeds']=[c['seed'] for c in chains];results.append(result)
        if args.compare_fits:
            linear=estimate(chains,plan,fit_power=1)
            q=result['extrapolation'];l=linear['extrapolation'];difference=None
            if q['intercept'] is not None and l['intercept'] is not None:
                delta=np.array(l['jackknife_intercepts'])-q['jackknife_intercepts'];n=len(delta)
                difference=dict(linear_minus_quadratic=l['intercept']-q['intercept'],
                    paired_chain_se=float(np.sqrt((n-1)/n*np.sum((delta-delta.mean())**2))))
            comparison=dict(physical=result['physical'],chains=result['chains'],measurements=result['measurements'],
                epsilons=result['epsilons'],finite_rates=result['rate_per_length'],finite_SE=result['statistical_se'],
                linear=l,quadratic=q,difference=difference,linear_flags=linear['flags'],
                quadratic_flags=result['flags'],runs=result['runs'],protocol=result['protocol'])
            comparisons.append(comparison)
            folder=root/'fit_comparison_groups';folder.mkdir(exist_ok=True)
            (folder/f'group_{group_index:03d}.json').write_text(json.dumps(comparison,indent=2,allow_nan=False)+'\n')
        # Preserve a completed temperature if a later validation is interrupted.
        intermediate=root/'analysis_groups';intermediate.mkdir(exist_ok=True)
        (intermediate/f'group_{group_index:03d}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        fit_summary={k:v for k,v in result['extrapolation'].items() if k!='jackknife_intercepts'}
        print(f"  Completed T={plan['parameters']['T']:g}: {fit_summary}",flush=True)
    results.sort(key=lambda r:r['physical']['T'])
    payload=dict(groups=results,analysis=dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        elapsed_seconds=time.monotonic()-started,run_count=len(folders)))
    (root/'rate_results.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    text=['# Frozen-NN Euclidean TST rates','',
        'Both crossing orientations, per unit length and time. Errors are measurement-chain statistical SEs.','']
    table=['T\tSIZE\tN_x\tG2\tchains\tmeasurements\trate_zero\tstatistical_se\tstatus']
    for r in results:
        p=r['physical'];T=p['T']
        text += [f'## Temperature {T:g}', '', '| Temperature | Displacement | Rate | Statistical SE | Chains |','|---:|---:|---:|---:|---:|']
        for e,v,se in zip(r['epsilons'],r['rate_per_length'],r['statistical_se']):
            text.append(f'| {T:g} | {e:.8g} | {v:.8g} | {se:.3g} | {r["chains"]} |' if se is not None else f'| {T:g} | {e:.8g} | {v:.8g} | unresolved | {r["chains"]} |')
        f=r['extrapolation'];value='nan' if f['intercept'] is None else f'{f["intercept"]:.12g}';se='nan' if f['statistical_se'] is None else f'{f["statistical_se"]:.12g}'
        table.append(f'{T:g}\t{p["L"]:g}\t{p["Nx"]}\t{p["g2"]:g}\t{r["chains"]}\t{r["measurements"]}\t{value}\t{se}\t{f["status"]}')
        text+=['',f'T={T:g}: zero-displacement estimate {value} ± {se} ({f["status"]}).','',*['- '+v for v in r['flags']],'',r['uncertainty_scope'],'']
        if f['intercept'] is not None:
            text += [f"Fit chi-square: {f['chi2_1dof']:.5g} for one degree of freedom; nominal p={f['nominal_p_1dof']:.4g}.",'']
        text+=['| Starting ensemble | Chains | Extrapolated rate | Statistical SE |','|---|---:|---:|---:|']
        for group,v in r['initial_groups'].items():
            gf=v['extrapolation'];gr='unresolved' if gf['intercept'] is None else f"{gf['intercept']:.8g}";gs='unresolved' if gf['statistical_se'] is None else f"{gf['statistical_se']:.3g}"
            text.append(f'| {group} | {v["chains"]} | {gr} | {gs} |')
        text+=['']
    (root/'rate_results.md').write_text('\n'.join(text)+'\n');(root/'TST_rates.tsv').write_text('\n'.join(table)+'\n');print('\n'.join(table))
    if args.compare_fits:
        write_comparison(root,comparisons,payload['analysis'])


def write_comparison(root,groups,provenance):
    """Keep the standard quadratic table and publish the fit comparison separately."""
    (root/'fit_comparison.json').write_text(json.dumps(dict(groups=groups,analysis=provenance),indent=2,allow_nan=False)+'\n')
    table=['T\tSIZE\tN_x\tG2\tlinear_rate\tlinear_SE\tquadratic_rate\tquadratic_SE\tlinear_chi2_1dof\tquadratic_chi2_1dof\tlinear_minus_quadratic\tpaired_difference_SE']
    lines=['# Linear and quadratic zero-displacement fits','',
        'The same fields, probes, weights and full covariance are used in both fits. '
        'Statistical errors recompute the covariance and refit after each whole-chain deletion. '
        'Linear means intercept + c1*epsilon; quadratic means intercept + c2*epsilon^2, without a linear term.','',
        '| T | Linear rate ± SE | Quadratic rate ± SE | Linear chi-square | Quadratic chi-square |',
        '|---:|---:|---:|---:|---:|']
    fmt=lambda v:'unresolved' if v is None else f'{v:.9g}'
    for g in groups:
        p=g['physical'];l=g['linear'];q=g['quadratic'];d=g['difference']
        values=[p['T'],p['L'],p['Nx'],p['g2'],l['intercept'],l['statistical_se'],q['intercept'],q['statistical_se'],
                l['chi2_1dof'],q['chi2_1dof'],d['linear_minus_quadratic'] if d else None,d['paired_chain_se'] if d else None]
        table.append('\t'.join('nan' if v is None else f'{v:.12g}' for v in values))
        lines.append(f'| {p["T"]:g} | {fmt(l["intercept"])} ± {fmt(l["statistical_se"])} | '
                     f'{fmt(q["intercept"])} ± {fmt(q["statistical_se"])} | {fmt(l["chi2_1dof"])} | {fmt(q["chi2_1dof"])} |')
    lines+=['','Each fit has one degree of freedom. Fit chi-squares/p-values are nominal diagnostics '
        'with estimated covariance. Three points do not establish either convergence law. '
        'Errors exclude extrapolation-form and other systematic uncertainties. '
        'The difference error in the TSV/JSON is paired: the two fitted rates are correlated.']
    (root/'fit_comparison.tsv').write_text('\n'.join(table)+'\n')
    (root/'fit_comparison.md').write_text('\n'.join(lines)+'\n');print('\n'.join(table))


if __name__=='__main__':main()
