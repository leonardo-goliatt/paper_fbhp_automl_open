#!/usr/bin/env python3
"""FBHP analysis v0.4. Fixed-test-set, run-level descriptive and exploratory analysis.
Requires numpy, pandas, scipy, statsmodels, matplotlib. Python >=3.8.
MAPE is reported in percent. No calibrated uncertainty or deployment claims.
"""
import argparse, json, itertools, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Publication typography (points at the exported figure size).
PUBLICATION_FONTS = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'font.size': 22, 'axes.titlesize': 24, 'axes.labelsize': 24,
    'xtick.labelsize': 20, 'ytick.labelsize': 20,
    'legend.fontsize': 19, 'legend.title_fontsize': 20,
    'figure.titlesize': 24, 'pdf.fonttype': 42,
}
plt.rcParams.update(PUBLICATION_FONTS)


MODELS = ['AutoGluon','AutoSklearn','FLAML','TPOT','H2O','Fedot']
METRICS = ['R2','RMSE','MAE','MAPE']

def export_model_summary_tables(df, tab):
    """Export run-level mean and sample SD; MAPE is in percent."""
    tab = Path(tab)
    tab.mkdir(parents=True, exist_ok=True)
    specs = [
        ('metrics', ['R2', 'RMSE', 'MAE', 'MAPE'],
         [r'$R^2$', 'RMSE', 'MAE', r'MAPE (\%)'],
         'Predictive performance by framework (mean and sample standard deviation).'),
        ('dispersion', ['MADM', 'Prediction_dispersion', 'RMSE'],
         ['MADM', r'Dispersion (\%)', 'RMSE'],
         'Prediction dispersion and RMSE by framework (mean and sample standard deviation).'),
    ]
    for name, cols, headers, caption in specs:
        values = df[['Model'] + cols].copy()
        for col in cols:
            values[col] = pd.to_numeric(values[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        grouped = values.groupby('Model')[cols].agg(['mean', 'std', 'count'])
        def fmt(mean, sd):
            if pd.isna(mean): return '--'
            if pd.isna(sd): return f'{mean:.3f}'
            return f'{mean:.3f} ($\\pm$ {sd:.3f})'
        lines = [r'\begin{table}[htbp]', r'\centering',
                 r'\caption{' + caption + '}', r'\label{tab:summary_' + name + '}',
                 r'\begin{tabular}{l' + 'c'*len(cols) + '}', r'\toprule',
                 ' & '.join(['Model'] + headers) + r' \\', r'\midrule']
        for model, row in grouped.iterrows():
            lines.append(' & '.join([str(model)] + [fmt(row[(c,'mean')], row[(c,'std')]) for c in cols]) + r' \\')
        lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}'])
        (tab / f'model_summary_{name}.tex').write_text('\n'.join(lines)+'\n', encoding='utf8')
        print('Table:', tab / f'model_summary_{name}.tex')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='json_automl_f1_pilot')
    p.add_argument('--output',default='analysis_f1_pilot')
    p.add_argument('--expected-runs',type=int,default=1)
    p.add_argument('--bootstrap',type=int,default=20000)
    p.add_argument('--legacy',action='store_true',help='Explicitly allow old JSON protocol; never mix protocols')
    a=p.parse_args()
    if a.expected_runs<1 or a.bootstrap<1: p.error('Positive counts required')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    tab=out/'tab'; tab.mkdir(exist_ok=True); img=out/'img'; img.mkdir(exist_ok=True)
    def save(name,rows):
        df=pd.DataFrame(rows); df.to_csv(tab/(name+'.csv'),index=False)
        if not df.empty:
            try: (tab/(name+'.tex')).write_text(df.to_latex(index=False,float_format='%.4f',escape=True),encoding='utf8')
            except (ImportError,TypeError): pass
        return df
    rows=[]; audit=[]; features=[]; details=[]; predictions=[]; seen=set(); reference=None; identity=None; protocols=set()
    for f in sorted(Path(a.input).glob('*.json')):
        entry={'file':f.name}
        try:
            r=json.loads(f.read_text())[0]; m=r['estimator']; run=int(r['run']); status=r.get('status','legacy')
            entry.update(Model=m,Run=run,status=status,error=r.get('error',''),model_details_error=r.get('model_details_error',''))
            if m not in MODELS: entry['decision']='excluded framework'; continue
            protocols.add('legacy' if status=='legacy' else 'revised')
            if status=='legacy' and not a.legacy: raise ValueError('Legacy record: use --legacy explicitly')
            if status not in ('complete','trained','failed','legacy'): raise ValueError('Incomplete record')
            y=np.asarray(r['y_test'],float).ravel(); z=np.asarray(r['y_pred'],float).ravel()
            if len(y)!=len(z) or len(y)<2 or not np.isfinite(y).all() or not np.isfinite(z).all(): raise ValueError('Invalid predictions')
            if (m,run) in seen: raise ValueError('Duplicate model/run')
            ident=(r['dataset'],r['target'],tuple(r['feature_names']))
            if identity is not None and (ident!=identity or not np.array_equal(reference,y)): raise ValueError('Different dataset, features or test targets')
            identity=ident; reference=y; seen.add((m,run))
            e=z-y; rmse=np.sqrt(np.mean(e**2)); denom=np.sum((y-y.mean())**2)
            row=dict(Model=m,Run=run,Seed=r.get('seed'),Status=status,R2=1-np.sum(e**2)/denom if denom else np.nan,RMSE=rmse,MAE=np.mean(abs(e)),MAPE=100*np.mean(abs(e/y)) if np.all(y!=0) else np.nan, Bias=e.mean(),Residual_SD=e.std(ddof=1))
            lo,hi=e.mean()-1.96*e.std(ddof=1),e.mean()+1.96*e.std(ddof=1)
            row.update(Residual_lower=lo,Residual_upper=hi,Residual_in_sample_pct=100*np.mean((e>=lo)&(e<=hi)))
            for k in ['training_time','inference_time','elapsed_time','time_budget','memory_available_gb','memory_total_gb','swap_used_gb','framework_version']:
                row[k]=r.get(k)
            t=r.get('training_time'); b=r.get('time_budget')
            row.update(budget_overrun=max(0,t-b) if t is not None and b else np.nan,budget_utilization=100*t/b if t is not None and b else np.nan,overrun=float(t>b) if t is not None and b else np.nan)
            row['MADM']=r.get('madm',r.get('mad')); row['Prediction_dispersion']=r.get('prediction_dispersion',r.get('uncertainty'))
            rows.append(row); predictions.append((m,run,y,z,rmse)); entry['decision']='included predictions'
            if status in ('complete','legacy'):
                fi=r.get('feature_importances',[])
                if len(fi)==len(ident[2]):
                    features.extend(dict(Model=m,Run=run,Feature=n,PFI=v) for n,v in zip(ident[2],fi))
            details.append(dict(Model=m,Run=run,Details=json.dumps(r.get('selected_model'),ensure_ascii=False)))
        except Exception as exc: entry['decision']='excluded'; entry['reason']=str(exc)
        finally: audit.append(entry)
    save('audit',audit)
    if len(protocols)>1: raise SystemExit('Mixed legacy/revised protocols: separate directories required')
    if not rows: raise SystemExit('No valid predictions; inspect audit.csv')
    df=pd.DataFrame(rows); rng=np.random.default_rng(1001)
    counts=[]
    for m in MODELS:
        g=df[df.Model==m]; runs=set(g.Run)
        counts.append(dict(Model=m,Valid=len(g),Complete=int(g.Status.isin(['complete','legacy']).sum()),Missing_runs=','.join(map(str,sorted(set(range(a.expected_runs))-runs))),Unexpected_runs=','.join(map(str,sorted(runs-set(range(a.expected_runs)))))))
    save('run_counts',counts)
    # PI normalization across individual runs, not framework means.
    bounds=[]; sensitivity=[]
    for label,metrics in [('PI',METRICS),('PI_RMSE_MAE',['RMSE','MAE'])]:
        normalized=[]
        for k in metrics:
            x=df[k]; lo=x.min(); hi=x.max(); bounds.append(dict(Index=label,Metric=k,Min=lo,Max=hi))
            v=(x-lo)/(hi-lo) if hi>lo else pd.Series(np.where(x.notna(),.5,np.nan),index=x.index)
            normalized.append(v if k=='R2' else 1-v)
        df[label]=pd.concat(normalized,axis=1).mean(axis=1,skipna=False)
    save('pi_bounds',bounds); save('run_metrics',df); save('selected_models',details)
    cols=METRICS+['PI','PI_RMSE_MAE','training_time','inference_time','elapsed_time','budget_overrun','budget_utilization','overrun','memory_available_gb','swap_used_gb','MADM','Prediction_dispersion','Bias','Residual_SD','Residual_lower','Residual_upper','Residual_in_sample_pct']
    summary=[]
    for m,g in df.groupby('Model'):
        for k in cols:
            x=pd.to_numeric(g[k],errors='coerce').dropna().to_numpy(); n=len(x)
            ci=[np.nan,np.nan]
            if n>=2: ci=np.quantile(rng.choice(x,size=(a.bootstrap,n),replace=True).mean(axis=1),[.025,.975])
            summary.append(dict(Model=m,Metric=k,N=n,Mean=x.mean() if n else np.nan,SD=x.std(ddof=1) if n>1 else np.nan,Median=np.median(x) if n else np.nan,CI_low=ci[0],CI_high=ci[1]))
    save('summary',summary)
    export_model_summary_tables(df, tab)
    # Exploratory Welch ANOVA and pairwise Welch tests with Holm correction.
    omnibus=[]; pairs=[]; assumptions=[]
    for k in METRICS+['PI']:
        groups={m:g[k].dropna().to_numpy() for m,g in df.groupby('Model') if g[k].notna().sum()>=2}
        for m,x in groups.items():
            assumptions.append(dict(Metric=k,Model=m,N=len(x),Shapiro_p=stats.shapiro(x).pvalue if len(x)>=3 and np.ptp(x)>0 else np.nan))
        if len(groups)<2: continue
        xs=list(groups.values()); lev=stats.levene(*xs,center='median').pvalue
        n=np.array([len(x) for x in xs]); v=np.array([x.var(ddof=1) for x in xs]); mu=np.array([x.mean() for x in xs]); K=len(xs)
        F=pv=df2=np.nan
        if np.all(v>0):
            w=n/v; center=np.sum(w*mu)/w.sum(); A=np.sum((1-w/w.sum())**2/(n-1)); df2=(K*K-1)/(3*A)
            F=(np.sum(w*(mu-center)**2)/(K-1))/(1+2*(K-2)*A/(K*K-1)); pv=stats.f.sf(F,K-1,df2)
        omnibus.append(dict(Metric=k,Welch_F=F,df1=K-1,df2=df2,p=pv,Levene_p=lev,Classical_ANOVA_p=stats.f_oneway(*xs).pvalue))
        local=[]
        for (m,x),(j,y) in itertools.combinations(groups.items(),2):
            vx=x.var(ddof=1); vy=y.var(ddof=1); nx=len(x); ny=len(y); se2=vx/nx+vy/ny; delta=x.mean()-y.mean()
            if se2<=0: continue
            dof=se2**2/((vx/nx)**2/(nx-1)+(vy/ny)**2/(ny-1)); se=np.sqrt(se2); q=stats.t.ppf(.975,dof); pp=2*stats.t.sf(abs(delta/se),dof)
            pooled=np.sqrt(((nx-1)*vx+(ny-1)*vy)/(nx+ny-2)); hedges=(1-3/(4*(nx+ny)-9))*delta/pooled if pooled else np.nan
            local.append(dict(Metric=k,A=m,B=j,N_A=nx,N_B=ny,Mean_difference=delta,CI_low=delta-q*se,CI_high=delta+q*se,Hedges_g=hedges,p=pp))
        if local:
            for r,adj in zip(local,multipletests([r['p'] for r in local],method='holm')[1]): r['p_Holm']=adj
            pairs.extend(local)
    save('assumptions',assumptions); save('anova',omnibus); save('pairwise_welch_holm',pairs)
    def box(k):
        groups=[(m,df.loc[df.Model==m,k].dropna()) for m in MODELS]; groups=[(m,x) for m,x in groups if len(x)]
        if not groups:return
        fig,ax=plt.subplots(figsize=(9,5.5)); ax.boxplot([x for m,x in groups]); ax.set_xticks(range(1,len(groups)+1)); ax.set_xticklabels([m for m,x in groups],rotation=30,ha='right'); ax.set_ylabel(k); fig.tight_layout(); fig.savefig(img/(k+'.png'),dpi=300); plt.close(fig)
    for k in METRICS+['PI','training_time','inference_time','elapsed_time','budget_utilization','Prediction_dispersion']: box(k)
    fi=save('pfi_runs',features)
    if not fi.empty:
        fs=fi.groupby(['Model','Feature']).PFI.agg(['count','mean','std']).reset_index(); save('pfi_summary',fs)
        ax=fs.pivot(index='Feature',columns='Model',values='mean').plot.bar(figsize=(12,6)); ax.set_ylabel('Increase in MSE'); ax.figure.tight_layout(); ax.figure.savefig(img/'pfi.png',dpi=300); plt.close(ax.figure)
    fig,ax=plt.subplots(figsize=(8,7)); best=[]; taylor=[]
    for m in MODELS:
        subset=[r for r in predictions if r[0]==m]
        if not subset:continue
        _,run,y,z,rmse=min(subset,key=lambda r:r[4]); ax.scatter(y,z,s=10,alpha=.45,label=m); best.append(dict(Model=m,Run=run,RMSE=rmse))
        for _,run,y,z,_ in subset:
            taylor.append(dict(Model=m,Run=run,SD=z.std(),Correlation=np.corrcoef(y,z)[0,1] if z.std()>0 and y.std()>0 else np.nan,Centered_RMSE=np.sqrt(np.mean(((z-z.mean())-(y-y.mean()))**2)),Observed_SD=y.std()))
    lo,hi=reference.min(),reference.max(); ax.plot([lo,hi],[lo,hi],'k--'); ax.set(xlabel='Observed FBHP',ylabel='Predicted FBHP'); ax.legend(); fig.tight_layout(); fig.savefig(img/'best_runs.png',dpi=300); plt.close(fig); save('best_runs',best); td=save('taylor_metrics',taylor)
    fig,ax=plt.subplots(subplot_kw={'projection':'polar'},figsize=(9,7)); ax.set_thetamin(0); ax.set_thetamax(180)
    for m,g in td.groupby('Model'): ax.scatter(np.arccos(g.Correlation.clip(-1,1)),g.SD,label=m,s=18)
    ax.scatter([0],[reference.std()],marker='*',label='Observed'); ax.set_xticks(np.arccos(np.array([-1,-.5,0,.5,.8,.95,1]))); ax.set_xticklabels(['-1','-.5','0','.5','.8','.95','1']); ax.legend(loc='upper right',bbox_to_anchor=(1.35,1.15)); fig.tight_layout(); fig.savefig(img/'taylor.png',dpi=300); plt.close(fig)
    notes='''All statistics are conditional on the fixed test partition. Runs are not independent datasets. Welch and pairwise Welch/Holm are exploratory; Holm is applied separately per metric. Difference CIs are unadjusted; bootstrap CIs resample runs with fixed PI bounds, not wells. Pilot n=1 does not support inference. MAPE is percent (legacy tables may use fractions). PI is cohort-dependent, with equal weights; constant metrics receive 0.5. RMSE/MAE-only PI is a sensitivity analysis. Residual limits are descriptive, not prediction intervals. Prediction dispersion is not uncertainty and no minimization/Pareto recommendation is made. PFI is signed increase in MSE, not causal importance or ablation. Best runs selected on test RMSE are retrospective illustrations. Timing excludes some framework setup and diagnostics; inference is batch API time, not deployment latency. Valid predictions from failed diagnostics are included and status is retained. Legacy timing cannot be split retrospectively. No conformal prediction is possible from test predictions alone.\n'''
    (out/'README.txt').write_text(notes,encoding='utf8'); print(pd.DataFrame(counts).to_string(index=False)); print('Results:',out)

if __name__=='__main__': main()
