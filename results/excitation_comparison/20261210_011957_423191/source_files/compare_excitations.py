"""Run from project root: python src/compare_excitations.py.
Uses original optimizers; saves all results without opening plot windows.
"""
from pathlib import Path
from datetime import datetime
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import experiments
import activation_funcs as act
from estimateFmax import estimate_fmax
from estimateDse import estimate_dse

MASS = 12.0
DURATION = 5.0
NOISES_MM = (0.1, 1.0)
SEEDS = range(20)
FMAX = 1500.0
DSE = 0.9998  # same reference as original estimator
DSE_SENS_NOMINAL = 0.9997764406809702  # original sensitivity script


def sine(f):
    return lambda t: act.sine(t, f=f)


def simulate(parameter, value, activation, duration=DURATION):
    overrides = {'f_max': FMAX, 'd_se': DSE}
    overrides[parameter] = float(value)
    df = experiments.run_experiment(duration=duration, mass=MASS,
                                    activation_function=activation,
                                    muscle_parameters=overrides)
    if df.empty or not np.isfinite(df[['time','tendon_length','tendon_velocity']]).all().all():
        raise ValueError('Invalid simulation')
    return df


def lengths(df, time):
    t = df.time.to_numpy()
    if t.shape != time.shape or not np.allclose(t, time, rtol=0, atol=1e-12):
        raise ValueError('Time grid mismatch')
    return df.tendon_length.to_numpy()


def normalized(q):
    return (q[2]-q[0])/(0.2*q[1]) if abs(q[1]) > 1e-12 else np.nan


def sensitivity(parameter, label, activation, theta, start, folder, frequency=None):
    runs = [simulate(parameter, theta*k, activation) for k in (.9,1,1.1)]
    time = runs[1].time.to_numpy()
    mask = time >= start
    L = [lengths(df,time) for df in runs]
    # mm of RMS length change per unit fractional parameter change.
    trajectory = 1000*np.sqrt(np.mean(((L[2][mask]-L[0][mask])/0.2)**2))
    if parameter == 'f_max':
        q = [df.tendon_contraction.max() for df in runs]
        v = [df.tendon_velocity.abs().max() for df in runs]
        metric = 'maximum contraction'
        extra = normalized(v)
    else:
        # Reproduce original five-cycle velocity metric separately from fixed 5 s fit.
        original = [simulate(parameter,DSE_SENS_NOMINAL*k,activation,5/frequency) for k in (.9,1,1.1)]
        q = [np.ptp(df.loc[df.time >= 2/frequency,'tendon_velocity'].to_numpy()) for df in original]
        metric = 'peak-to-peak velocity (last 3 of 5 cycles)'
        extra = np.nan
    for k,df in zip(('minus','nominal','plus'),runs):
        df.to_csv(folder/f'{parameter}_{label}_{k}.csv',index=False)
    return dict(parameter=parameter,excitation=label,scalar_metric=metric,
                scalar_sensitivity=normalized(q), peak_velocity_sensitivity=extra,
                feature_minus=q[0],feature_nominal=q[1],feature_plus=q[2],
                length_sensitivity_mm=trajectory)


def estimate_condition(parameter,label,activation,theta,start,validation,folder):
    optimizer = estimate_fmax if parameter=='f_max' else estimate_dse
    reference = simulate(parameter,theta,activation)
    time = reference.time.to_numpy(); clean = reference.tendon_length.to_numpy()
    mask = time >= start
    val = simulate(parameter,theta,validation)
    vt = val.time.to_numpy(); vl = val.tendon_length.to_numpy()
    cache = {theta:clean}
    def predict(value):
        if value not in cache:
            cache[value] = lengths(simulate(parameter,value,activation),time)
        return cache[value]
    rows=[]; attempts=[]
    for noise,seed in [(0,None)]+[(n,s) for n in NOISES_MM for s in SEEDS]:
        print(parameter,label,noise,seed,flush=True)
        measured = clean.copy() if seed is None else clean + np.random.default_rng(seed).normal(0,noise/1000,len(time))
        row=dict(parameter=parameter,excitation=label,noise_mm=noise,seed=seed)
        try:
            estimate,source,details=optimizer(measured,mask,predict)
        except RuntimeError as exc:
            rows.append(dict(row,status='failed',message=str(exc)))
            pd.DataFrame(rows).to_csv(folder/f'{parameter}_{label}_estimates.csv',index=False)
            continue
        prediction=predict(estimate)
        vp=lengths(simulate(parameter,estimate,validation),vt)
        row.update(status='ok',estimate=estimate,absolute_error_pct=100*abs(estimate-theta)/abs(theta),
                   fit_rmse_mm=1000*np.sqrt(np.mean((prediction[mask]-measured[mask])**2)),
                   validation_rmse_mm=1000*np.sqrt(np.mean((vp-vl)**2)),source=source)
        rows.append(row)
        attempts.extend([dict(d,parameter=parameter,excitation=label,noise_mm=noise,seed=seed) for d in details])
        pd.DataFrame(rows).to_csv(folder/f'{parameter}_{label}_estimates.csv',index=False)
        pd.DataFrame(attempts).to_csv(folder/f'{parameter}_{label}_attempts.csv',index=False)
        if seed is None or seed==0:
            pd.DataFrame(dict(time=time,clean=clean,measured=measured,prediction=prediction,used_for_fit=mask)).to_csv(folder/f'{parameter}_{label}_{noise:g}mm_fit.csv',index=False)
            pd.DataFrame(dict(time=vt,reference=vl,prediction=vp)).to_csv(folder/f'{parameter}_{label}_{noise:g}mm_validation.csv',index=False)
    return rows


def main():
    folder=experiments.RESULTS_PATH/'excitation_comparison'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    snapshot=folder/'source_files'; snapshot.mkdir()
    for p in [Path(__file__),Path(experiments.__file__),Path(experiments.__file__).parent/'activation_funcs.py',Path(experiments.__file__).parent/'pam_model.py',Path(experiments.__file__).parent/'estimateFmax.py',Path(experiments.__file__).parent/'estimateDse.py',experiments.CONFIG_PATH,experiments.MODEL_PATH]:
        shutil.copy2(p,snapshot/p.name)
    # Screen only sensitivity, never estimation error, before selecting second force input.
    candidates=[('step',act.step),('sine_0.25Hz',sine(.25)),('sine_0.5Hz',sine(.5)),('sine_1Hz',sine(1))]
    sens=[sensitivity('f_max',name,a,FMAX,1,folder) for name,a in candidates]
    base=abs(sens[0]['scalar_sensitivity'])
    valid=[i for i in range(1,len(sens)) if np.isfinite(sens[i]['scalar_sensitivity'])]
    if not np.isfinite(base) or not valid: raise ValueError('Undefined force sensitivity')
    idx=max(valid,key=lambda i:abs(abs(sens[i]['scalar_sensitivity'])-base))
    # Fixed rule: select largest absolute difference from step sensitivity.
    if np.isclose(abs(sens[idx]['scalar_sensitivity']),base,rtol=.05,atol=1e-8):
        print('WARNING: force sensitivity contrast is small; consider additional inputs before estimation.',flush=True)
    conditions=[('f_max',*candidates[0],FMAX,1,sine(.75)),('f_max',*candidates[idx],FMAX,1,sine(.75))]
    for f in (1.,1.1):
        name=f'sine_{f:.1f}Hz'; a=sine(f)
        sens.append(sensitivity('d_se',name,a,DSE,0,folder,f))
        conditions.append(('d_se',name,a,DSE,0,act.step))
    selected={(p,n) for p,n,*_ in conditions}
    for r in sens: r['selected_for_estimation']=(r['parameter'],r['excitation']) in selected
    sdf=pd.DataFrame(sens); sdf.to_csv(folder/'sensitivity.csv',index=False)
    (folder/'settings.json').write_text(json.dumps(dict(mass=MASS,duration=DURATION,noise_mm=NOISES_MM,seeds=list(SEEDS),fmax=FMAX,dse=DSE,selected=list(sorted(selected)),force_fit_start=1,damping_fit_start=0,force_validation='0.75 Hz',damping_validation='step'),indent=2))
    for p in ('f_max','d_se'):
        s=sdf[sdf.parameter==p]; fig,ax=plt.subplots(figsize=(7,4)); ax.bar(s.excitation,s.scalar_sensitivity.abs()); ax.set_ylabel('Absolute normalized scalar sensitivity'); ax.tick_params(axis='x',rotation=20); fig.tight_layout(); fig.savefig(folder/f'{p}_sensitivity.png',dpi=300); plt.close(fig)
    rows=[]
    for condition in conditions:
        rows.extend(estimate_condition(*condition,folder))
        pd.DataFrame(rows).to_csv(folder/'all_estimates.csv',index=False)
    raw=pd.DataFrame(rows)
    for col in ('estimate','absolute_error_pct','validation_rmse_mm'):
        if col not in raw: raw[col]=np.nan
    ok=raw[raw.status=='ok']; summary=raw.groupby(['parameter','excitation','noise_mm']).size().rename('attempted').to_frame()
    stats=ok.groupby(['parameter','excitation','noise_mm']).agg(successful=('estimate','size'),mean_error_pct=('absolute_error_pct','mean'),std_error_pct=('absolute_error_pct','std'),max_error_pct=('absolute_error_pct','max'),mean_validation_rmse_mm=('validation_rmse_mm','mean'))
    summary=summary.join(stats).reset_index(); summary['successful']=summary['successful'].fillna(0).astype(int); summary=summary.merge(sdf,on=['parameter','excitation'],how='left'); summary.to_csv(folder/'comparison_summary.csv',index=False)
    for p in ('f_max','d_se'):
        s=summary[(summary.parameter==p)&(summary.noise_mm>0)]; names=s.excitation.unique(); x=np.arange(len(names)); fig,axes=plt.subplots(1,2,figsize=(10,4));
        ss=s.drop_duplicates('excitation').set_index('excitation').reindex(names); axes[0].bar(x,ss.length_sensitivity_mm); axes[0].set_ylabel('RMS length sensitivity [mm / fractional change]')
        for j,n in enumerate(NOISES_MM):
            v=s[s.noise_mm==n].set_index('excitation').reindex(names); axes[1].bar(x+(j-.5)*.32,v.mean_error_pct,.32,label=f'{n:g} mm noise')
        axes[1].set_ylabel('Mean absolute parameter error [%]'); axes[1].legend()
        for ax in axes: ax.set_xticks(x,names,rotation=15)
        fig.tight_layout(); fig.savefig(folder/f'{p}_length_sensitivity_vs_error.png',dpi=300)
        axes[0].clear(); axes[0].bar(x,ss.scalar_sensitivity.abs()); axes[0].set_ylabel('Absolute normalized scalar sensitivity'); axes[0].set_xticks(x,names,rotation=15)
        fig.tight_layout(); fig.savefig(folder/f'{p}_scalar_sensitivity_vs_error.png',dpi=300); plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4)); groups=[]; labels=[]
        for name in names:
            for n in NOISES_MM:
                v=ok[(ok.parameter==p)&(ok.excitation==name)&(ok.noise_mm==n)].absolute_error_pct.dropna().to_numpy()
                if len(v): groups.append(v); labels.append(f'{name}\n{n:g} mm')
        if groups: ax.boxplot(groups); ax.set_xticks(range(1,len(labels)+1),labels)
        ax.set_ylabel('Absolute parameter error [%]'); fig.tight_layout(); fig.savefig(folder/f'{p}_error_distribution.png',dpi=300); plt.close(fig)
    print('Saved:',folder)

if __name__=='__main__': main()
