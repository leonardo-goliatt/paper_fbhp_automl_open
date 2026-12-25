#!/usr/bin/python
# -*- coding: utf-8 -*-
# pip install --break-system-packages --user


# https://acsess.onlinelibrary.wiley.com/doi/10.2136/vzj2018.07.0141
import numpy as np
import matplotlib
import pandas as pd
import math
import matplotlib.pyplot as pl
import scipy as sp
import glob
import seaborn as sns
import re
import os, sys
import itertools
import hydroeval as he
from scipy import stats
import pickle
from permetrics.regression import RegressionMetric

from sklearn.metrics import  r2_score, mean_squared_error, mean_absolute_error

#from util.metrics import rrmse, agreementindex,  lognashsutcliffe,  nashsutcliffe

import skill_metrics as sm

#%%-----------------------------------------------------------------------------
pd.options.display.float_format = '{:.3f}'.format
palette_color="Blues_r"

def fmt(x,fm='%1.3f'): 
    if (type(x) == str or type(x) == tuple or type(x) == list):
        return str(x)
    else:
      if (abs(x)>0.001 and abs(x)<1e0):
        return fm % x   
      else:
        return fm % x #return '%1.3f' % x
  
def fstat(x):
  #m,s= '{:1.4g}'.format(np.mean(x)), '{:1.4g}'.format(np.std(x))
  #m,s, md= fmt(np.mean(x)), fmt(np.std(x)), fmt(np.median(x)) 
  m,s, md= np.mean(x), np.std(x), np.median(x) 
  #text=str(m)+'$\pm$'+str(s)
  s = '--' if s<1e-8 else s
  text=fmt(m)+' ('+fmt(s)+')'#+' ['+str(md)+']'
  return text

    

# http://www.jesshamrick.com/2016/04/13/reproducible-plots/
def set_style():
    # This sets reasonable defaults for size for
    # a figure that will go in a paper
    sns.set_context("paper")
    #pl.style.use(['seaborn-white', 'seaborn-paper'])
    #matplotlib.rc("font", family="Times New Roman")
    #(_palette("Greys", 1, 0.99, )
    #sns.set_palette("Blues_r", 1, 0.99, )
    sns.set_palette(palette_color, )
    sns.set_context("paper", font_scale=1.8, 
        rc={"font.size":16,"axes.titlesize":16,"axes.labelsize":16,
            'xtick.labelsize':16,'ytick.labelsize':16,
            'font.family':"Times New Roman", }
        ) 
    # Set the font to be serif, rather than sans
    #sns.set(font='serif', font_scale=1.4,)
    
    # Make the background white, and specify the
    # specific font family
    sns.set_style(style="white", rc={
        #"font.family": "serif",
        "font.serif": ["Times", "Palatino", "serif"]
    })
    
    #os.system('rm -rf ~/.cache/matplotlib/tex.cache/')
    #pl.rc('font',**{'family':'sans-serif','sans-serif':['Helvetica']})
    
    
    pl.rc('font', family='serif',  serif='Times')
    pl.rc('text', usetex=True)


    
#%%-----------------------------------------------------------------------------
basename=BASENAME='sc_'

tex_dic={
'dir'                   :['./latex_'+basename+'/'],
'anova_table'           :[],
'tukey_table'           :[],
'comp_table'            :[],
'comp_fig'              :[],
'radar_fig'             :[],
'param_fig'             :[],
'unc_table'             :[],
'unc_fig'               :[],
'err_table'             :[],
'bstmdlsct_fig'         :[],
'bstmdlvar_fig'         :[],
'actvar_fig'            :[],
'comp_table'            :[],
'var_fig'               :[],
'comp_table'            :[],
'comp_table'            :[],
'comp_table'            :[],
}

cpt = 'Caption to be inserted.'
#%%-----------------------------------------------------------------------------
    
import json
set_style()

json_files  = []
json_files   += glob.glob('./json_automl_f*/*.json')
json_files.sort()

A=pd.DataFrame()
for json_file in json_files:    
    with open(json_file, 'r') as fp:
        df = json.load(fp)
    
    df=pd.DataFrame(df)
    A = pd.concat([A,df])
  
#%%
# remove/collect information

#A=A[A['ALGO']=='CMA-ES: Covariance Matrix Adaptation Evolutionary Strategy']
#A=A[A['RUN']<30]
#A=A[A['RUN']>0]

#%%
aux = A.iloc[0]

#%%
models_to_remove = []
for m in models_to_remove:
    A = A[A['estimator'] != m]    

datasets_to_remove = []
for m in datasets_to_remove:
    A = A[A['dataset'] != m]    

    
metrics_dict={
        #'R':'R',
        'R2':'R$^2$', 
        'RMSE':'RMSE',
        'MAE':'MAE',
        #'MAPE':'MAPE',
        'A10':'A10',
      }
metrics = list(metrics_dict.values())
metrics_max =  ['NSE', 'VAF', 'R', 'Accuracy','R$^2$', 'KGE', 'WI', 'A10']    

steps=['TEST']

C = []
for step in steps:
    for k in range(len(A)):
        df=A.iloc[k]
        y_true = pd.DataFrame(df['y_test'], columns=[df['target']])
        y_pred = pd.DataFrame(df['y_pred'], columns=[df['target']])
        #print (k, df['EST_PARAMS'])
        
        run = df['run']
        ds_name = df['dataset']      
        var_names = y_true.columns
        
        
        if len(y_true)>0:
            for v in var_names:
                y_true_, y_pred_ = y_true[v].values, y_pred[v].values
                evaluator = RegressionMetric(y_true_, y_pred_, decimal=3)
                list_metrics = list(metrics_dict.keys())
                dict_results = evaluator.get_metrics_by_list_names(list_metrics)

                dic     = {'Run':run, 'Output':v, 
                          'Active Features':None, 'Seed':df['seed'], 
                          'Dataset':ds_name, 'Phase':step, 'SI':None,
                          'y_true':y_true.values.ravel(), 
                          'y_pred':y_pred.values.ravel(),
                          'Estimator':df['estimator']}
                for j in dict_results:
                    dic[metrics_dict[j]]=dict_results[j]
                    
                C.append(dic)
    
del(A)
#%%
        
C = pd.DataFrame(C)
C = C.reindex(sorted(C.columns), axis=1)
C['Dataset'] = [i.split('-')[0] for i in C['Dataset']]

#%%
for f,df in C.groupby(['Phase', ]):
 if f!='TRAIN':
    anova=[]
    #df1 = df[df['Estimator']!=ref_estimator]
    df1=df
    for (d,o),df2 in df1.groupby(['Dataset','Output', ]):    
            #if f=='TRAIN':
                print('\n'+'='*80+'\n'+str(d)+' '+str(f)+' '+str(o)+'\n'+'='*80)
                nam = 'Estimator'
                groups=df2.groupby(nam,)
                print(df2['Estimator'].unique())
                if len(groups)>1:
                    for m in metrics:
                        #-pl.figure()
                        dic={}
                        for g, dg in groups: 
                            #-h=sns.distplot(dg[m].values, label=g)
                            dic[g]=dg[m].values
                            
                        #f_, p_ = stats.f_oneway(*dic.values())
                        f_, p_ = stats.kruskal(*dic.values())
                        #-h.legend(); h.set_xlabel(m); 
                        #-h.set_title('Dataset: '+d+'\n F-statistic = '+fmt(f_)+', '+'$p$-value = '+fmt(p_));
                        #-h.set_title('Dataset: '+d+' ($p = $'+fmt(p_)+')');
                        #-pl.ylabel(m)
                        #-pl.show()     
                        anova.append({ #m:fmt(p_),
                                      'Phase':f, 
                                      'Output':o,'Metric':m, 'F-value':fmt(f_), 
                                      'p-value':fmt(p_,"%1.3e"), 'Dataset':d})

    if len(groups)>1:
        anova=pd.DataFrame(anova)
        #print(anova)
        
        
        groups=anova.groupby(['Dataset', 'Output'])
        p_value_table=[]
        for g, dg in groups:
            dic = dict(zip(dg['Metric'],dg['p-value']))
            dic[' Dataset'] = g[0]
            dic[' Output'] = g[1]
            p_value_table.append(dic)
        
        p_value_table = pd.DataFrame(p_value_table)        
        
        fn = f"{basename}_p_values_{f}.tex"        
        fn = re.sub('-', '_', re.sub('/', '', fn)).lower()      
        p_value_table = p_value_table.reindex(sorted(p_value_table.columns), axis=1)        
        p_value_table.to_latex(buf=fn, index=False)        
        print(p_value_table)
        aux = p_value_table.to_latex(index=False, escape=False, label=fn, caption=cpt)       
        # Append LaTeX table to dictionary entry
        tex_dic['anova_table'].append(aux)
        
#%%   
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multicomp import MultiComparison

for (f,dt),df in C.groupby(['Phase', 'Dataset',]):
    #df1 = df[df['Estimator']!=ref_estimator]
    if f!='TRAIN':
        df1=df
        print('\n'+'='*80+'\n'+str(dt)+' '+str(f)+'\n'+'='*80)
        for (o),df2 in df1.groupby(['Output', ]):    
                #print(str(d))
                nam = 'Estimator'
                groups=df2.groupby(nam,)
                #print(df2[nam].unique())
                            
                reject_table=pd.DataFrame()
                for m in metrics:
                    #print ('\n', o, m)
                    l=[]
                    for g, dg in groups: 
                        l+=[{nam:g, m:i} for i in dg[m] ]
                      
                    df1 = pd.DataFrame(l)
                    mc = MultiComparison(df1[m].values, df1[nam].values)
                    result = mc.tukeyhsd()         
                    #print(result)
                    #print(mc.groupsunique)
                    
                    d = pd.DataFrame()
                    for ng in range(len(mc.pairindices)):
                        p = mc.pairindices[ng]
                        d['$G_'+str(ng)+'$']=[mc.groupsunique[j] for j in p]
                        
                        
                    d['$\mu_{G_1}-\mu_{G_2}$']=result.meandiffs
                    d['Lower']=result.confint[:,0]
                    d['Upper']=result.confint[:,1]
                    d['Reject']=result.reject
                    #print (d.to_latex(index=None))
                    
                    reject_table['$G_0$']=d['$G_0$']
                    reject_table['$G_1$']=d['$G_1$']
                    reject_table[m]=d['Reject']
            
                #print (reject_table.to_latex(index=None))
                print (reject_table)
                
                # Construct the filename
                fn = f"{basename}tukey_{o}_{dt}_{f}.tex"
                
                # Sanitize filename: remove slashes, replace spaces and hyphens with underscores, make lowercase
                fn = re.sub(r'[\/\- ]', '_', fn).lower()
                
                # Save the LaTeX table to a file
                reject_table.to_latex(buf=fn, index=False, caption=cpt)
                
                # Print the final filename for debugging
                print(fn)
                
                # Generate LaTeX table string with caption and label (escape=False preserves LaTeX syntax)
                aux = reject_table.to_latex(index=False, escape=False, label=fn, caption=cpt)
                
                # Append the LaTeX table to the dictionary entry
                tex_dic['tukey_table'].append(aux)                


#%%

def format_df_table(df, ref_colum, columns):
        
    # Recreate the formatted summary using string format mean (± std)
    formatted_summary = pd.DataFrame()
    
    # Format each metric as "mean (± std)"
    for metric in columns:
        formatted_summary[metric] = df.groupby(ref_colum)[metric].agg(['mean', 'std']).apply(
            lambda row: f"{row['mean']:.3f} (± {row['std']:.3f})" if pd.notnull(row['std']) else f"{row['mean']:.3f}",
            axis=1
        )

    # Convert to LaTeX table with caption and label
    latex_table = formatted_summary.to_latex(
        caption="Performance metrics by model (mean ± std).",
        label="tab:model_metrics_summary",
        escape=False,
        index=True,
        column_format="l" + "c" * len(formatted_summary.columns),    )
    
    # Save to file
    latex_file_path = "./model_metrics_summary.tex"
    with open(latex_file_path, "w") as f:
        f.write(latex_table)
    
    return formatted_summary


def plot_model_metrics(df, METRICS, save_fig=False, output_dir='./img'):
   
    
    if save_fig and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    n_metrics = len(METRICS)
    ncols = 2
    nrows = math.ceil(n_metrics / ncols)
    
    fig, axes = pl.subplots(nrows=nrows, ncols=ncols, figsize=(12, 12))
    axes = axes.flatten()

    for ax, metric in zip(axes, METRICS):
        # ✅ COMPUTE STATISTICS FOR ERROR BARS
        model_stats = df.groupby('Model')[metric].agg(['mean', 'std', 'count']).reset_index()
        model_stats['sem'] = model_stats['std'] / np.sqrt(model_stats['count'])  # Standard Error
        
        # ✅ PROFESSIONAL BARPLOT WITH ERROR BARS
        bars = ax.bar(model_stats['Model'], model_stats['mean'],
                     yerr=model_stats['sem'],
                     capsize=6,
                     error_kw={
                         'elinewidth': 1.8,
                         'capthick': 1.0,
                         'ecolor': '#d62728'  # Publication red
                     },
                     color=pl.cm.Blues_r(np.linspace(0.3, 0.9, len(model_stats))),
                     alpha=0.85,
                     edgecolor='black',
                     linewidth=1.0)
        
        # ✅ VALUE LABELS ON BARS
        for bar, mean_val, sem_val in zip(bars, model_stats['mean'], model_stats['sem']):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., 
                   height + sem_val*1.2,
                   f'{mean_val:.3f}', 
                   ha='center', va='bottom',
                   fontweight='bold', 
                   rotation=90,
                   #fontsize=9,
                   )
        
        # ✅ SCIENTIFIC FORMATTING
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        #ax.set_title(f'{metric}', fontweight='bold', pad=12, fontsize=12)
        ax.grid(axis='y', linestyle='--', alpha=0.4, linewidth=0.8)
        ax.set_ylabel(f'{metric}', fontweight='bold')
        
        # ✅ REFERENCE LINES (publication standard)
        if metric == 'MSE':
            ax.axhline(y=0.025, color='red', ls=':', lw=2, alpha=0.8, 
                      label='Baseline')
        elif metric == 'R²':
            ax.axhline(y=0.80, color='red', ls=':', lw=2, alpha=0.8, 
                      label='Baseline')
        
        # ✅ CLEAN SPINES
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)

    # Remove extra subplots
    for i in range(len(METRICS), len(axes)):
        fig.delaxes(axes[i])

    # ✅ MAIN TITLE & SUBTITLE
    #fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold', y=0.98)
    #fig.supxlabel('Models', fontsize=12, fontweight='bold')
    #fig.text(0.02, 0.02, 
    #         'Mean ± SEM | 5×3 Repeated Cross-Validation | n=120 samples', 
    #         fontsize=9, style='italic',
    #         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))

    pl.tight_layout(pad=2.0)
    
    # ✅ MULTI-FORMAT PUBLICATION EXPORT
    if save_fig:
        os.system(f"mkdir -p {FOLDER_FIG}")
        filename = f"{BASENAME}_cmp_metrics.png".replace(" ", "_").replace("/", "_")
        
        # High-quality PNG
        pl.savefig(os.path.join(output_dir, filename), 
                   dpi=300, bbox_inches='tight', facecolor='white')
        
        # Vector formats for papers
        pl.savefig(os.path.join(output_dir, filename.replace('.png', '.pdf')), 
                   format='pdf', bbox_inches='tight')
        pl.savefig(os.path.join(output_dir, filename.replace('.png', '.svg')), 
                   format='svg', bbox_inches='tight')
        
        pl.close()
        print(f"✅ Publication plots saved: {filename} (PNG/PDF/SVG)")
    else:
        pl.show()


def compute_performance_index(df_results, METRICS, save_fig=False, output_dir='./img'):
    """Compute a weighted Performance Index (PI) and rank models."""
    weight_array = np.array([1/len(METRICS)] * len(METRICS))
    df_normalized = df_results[METRICS].copy()

    if save_fig and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Normalize and invert error metrics so higher is better
    for col in df_normalized.columns:
        df_normalized[col] = (df_normalized[col] - df_normalized[col].min()) / \
                             (df_normalized[col].max() - df_normalized[col].min())

    error_metrics = [i if i not  in metrics_max else None for i in metrics]
    for m in error_metrics:
        if m in df_normalized.columns:
            df_normalized[m] = 1 - df_normalized[m]

    # Compute PI
    df_results['PI'] = (df_normalized * weight_array).sum(axis=1)
    df_ranked = df_results.sort_values(by='PI', ascending=False).reset_index(drop=True)
    df_ranked['Rank'] = df_ranked.index + 1
    print("\n📊 Ranked Models by Performance Index (PI):")
    print(df_ranked[['Model', 'PI', 'Rank'] + METRICS])
        
    # Group by model and calculate mean PI
    model_stats = df_ranked.groupby('Model')['PI'].agg(['mean', 'std']).reset_index()
    model_stats = model_stats.sort_values(by='mean', ascending=False).reset_index(drop=True)
    model_stats['Rank'] = model_stats.index + 1
    print("\n📊 Mean PI Scores Across Runs:")
    print(model_stats[['Rank', 'Model', 'mean', 'std']])

    pi_scores_df = model_stats[['Rank', 'Model', 'mean', 'std']]
    # Format mean ± std as a single column
    pi_scores_df["PI"] = pi_scores_df.apply(
        lambda row: f"{row['mean']:.3f} (± {row['std']:.3f})", axis=1
    )
    
    # Select only desired columns
    latex_df = pi_scores_df[["Rank", "Model", "PI"]]
    
    # Generate LaTeX table
    latex_pi_path = "./pi_scores_table.tex"
    latex_pi = latex_df.to_latex(
        index=False,
        escape=False,
        caption="Mean PI scores across model runs with standard deviation.",
        label="tab:pi_scores",
        column_format="ccl"
    )
    
    with open(latex_pi_path, "w") as f:
        f.write(latex_pi)
        
    # In compute_performance_index, replace plot section with:
    fig, ax = pl.subplots(figsize=(6, 5))
    bars = ax.bar(range(len(model_stats)), model_stats['mean'], 
                  yerr=model_stats['std'], capsize=6, alpha=0.85, 
                  edgecolor='black', linewidth=1.0, color=sns.color_palette("Blues_r", len(model_stats)))
                  
    # Value labels
    for i, (bar, mean_val) in enumerate(zip(bars, model_stats['mean'])):
        ax.text(bar.get_x() + bar.get_width()/2., mean_val + model_stats['std'].iloc[i]*1.1,
               f'{mean_val:.3f}', ha='center', va='bottom', fontweight='bold', rotation=90)
    
    ax.set_xticks(range(len(model_stats)))
    ax.set_xticklabels(model_stats['Model'], rotation=45, ha='right')
    ax.set_ylabel('Performance Index (PI)', fontweight='bold')
    #ax.set_title('Model Ranking by Performance Index', fontweight='bold', pad=35)
    ax.grid(True, axis='y', alpha=0.3)
    
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    
    pl.tight_layout()
    
    
    
    if save_fig:
        filename = f"{BASENAME}_pi.png".replace(" ", "_").replace("/", "_")
        pl.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight', transparent=True)
        pl.close()
    else:
        pl.show()


    return df_ranked


def run_anova_and_tukey(df, METRICS):
    for metric in METRICS:
        groups = df.groupby('Model')[metric].apply(list).values
        f, p = stats.f_oneway(*groups)
        print(f"\nANOVA {metric}: F={f:.2f}, p={p:.4f}")
        tukey = pairwise_tukeyhsd(endog=df[metric], groups=df['Model'], alpha=0.05)
        print(tukey.summary())

    # Prepare ANOVA summary table
    anova_results = []
    
    # Calculate ANOVA F and p-values for each metric
    for metric in metrics:
        groups = df.groupby('Model')[metric].apply(list).values
        f, p = stats.f_oneway(*groups)
        anova_results.append({'Metric': metric, 'F-value': round(f, 3), 
                              #'p-value': round(p, 4),
                              'p-value': p #if p>1e-4 else '$<10^{-4}$',
                              })

    # Convert to DataFrame and pivot to get metrics as columns
    anova_df = pd.DataFrame(anova_results).set_index('Metric').T

    # Reformat p-values to scientific (exponential) notation
    anova_df.loc['p-value'] = anova_df.loc['p-value'].apply(lambda x: f"{x:.3e}")
    anova_df.loc['F-value'] = anova_df.loc['F-value'].apply(lambda x: f"{x:.3f}")

    # Save ANOVA summary table to LaTeX format
    anova_latex_path = "./anova_summary_table.tex"
    
    # Format the DataFrame as LaTeX with caption and label
    latex_anova = anova_df.to_latex(
        caption="ANOVA F and p-values for each performance metric across models.",
        label="tab:anova_metrics",
        escape=False,
        index=True,
        column_format="l" + "c" * len(anova_df.columns)
    )
    
    # Save to .tex file
    with open(anova_latex_path, "w") as f:
        f.write(latex_anova)
        
#%%
save_fig, FOLDER_FIG= False, './img'
aux=[]
for (f,d,o,), df in C.groupby(['Phase', 'Dataset', 'Output',]):
    if f=='TEST':
        print(f,d,o,)
        df['Model']=df['Estimator']
        aux=df[['Model']+metrics]
        run_anova_and_tukey(aux, metrics)
        formatted_summary = format_df_table(aux, 'Model', metrics)
        print(formatted_summary)
        plot_model_metrics(aux, metrics, save_fig=save_fig, output_dir=FOLDER_FIG)
        df_ranked = compute_performance_index(aux, metrics, save_fig=save_fig, output_dir=FOLDER_FIG)
        #print(df_ranked)
        
#%%
aux=[]
for (f,d,e,o,), df in C.groupby(['Phase', 'Dataset', 'Estimator','Output',]):
    #print(d,f,e,o,len(df))
    dic={}
    dic['Dataset']=d
    dic['Phase']=f
    dic['Output']=o
    dic['Estimator']=e
    for f in metrics:
        dic[f]= fstat(df[f])
    
    aux.append(dic)
    
tbl = pd.DataFrame(aux)
tbl = tbl[tbl['Phase']=='TEST']


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.options.display.width=140
df_table=[]
for (f,d,o), df in tbl.groupby(['Phase', 'Dataset','Output']):
#for (d,f), df in tbl.groupby(['Dataset','Phase', ]):
    for m in metrics:
        x, s = [], []
        for v in df[m].values:
            x_,s_ = v.split(' ')
            x_    = float(x_)
            x.append(x_)
            s.append(s_)
        
        x_idx     = np.argmax(x) if m in metrics_max else np.argmin(x)
        x         =[fmt(i) for i in x]
        x[x_idx]  = '{ \\bf '+x[x_idx]+'}'
        
        df[m]     = [ i+' '+j for (i,j) in zip(x,s)]
        
        
    fn = basename+'_comparison_datasets'+'_table_'+d.lower()+'_'+f.lower()+'.tex'
    fn = re.sub('\^','', re.sub('\$','',fn))
    fn = re.sub('\(','', re.sub('\)','',fn))
    fn = re.sub(' ','_', re.sub('\/','',fn))
    
    print('\n'+'='*80+'\n'+str(d)+' '+str(f)+'\n'+'='*80)
    print(fn)
    df['Modeling Phase']=df['Phase']
    df.drop(['Phase',], axis=1)
    #df1=df[['Modeling Phase', 'Dataset', 'Estimator', 'R', 'VAF', 'RMSE (MJ/m$^2$)', 'MAE (MJ/m$^2$)', 'NSE']]
    df1=df[['Modeling Phase', 'Dataset', 'Output', 'Estimator', ]+metrics]
    #df.drop(['Output', 'Dataset', 'Phase'], axis=1, inplace=True)
    print(df1)
    df1.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df1.shape[1])
    df_table.append(df1)

df_table=pd.concat(df_table)

fn = basename+'_comparison_datasets'+'_table'+'.tex'
fn = re.sub('-','_', re.sub('\/','',fn)).lower()
df_table.drop(labels=['Modeling Phase'], axis=1, inplace=True)
df_table.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1])
#print(df_table)

os.system('cp '+fn+'.tex'+' ./latex/tables/')

aux = df_table.to_latex( index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1])
tex_dic['comp_table'].append(aux)

#sys.exit()
#%%    
# radarchart
C1 = C[C['Phase']=='TEST']
for (f,d,o,), df in C1.groupby(['Phase', 'Dataset', 'Output',]):
    #if f!='TEST':
        #print(df[metrics].columns)
        print(f,d,o)
        df_estimator=df.groupby(['Estimator'])[metrics].agg(np.mean)
        df_estimator.index=df_estimator.index.values

        categories=df_estimator.columns
        N = len(categories)
        
        for i in df_estimator.columns: 
            if i in metrics_max:
                df_estimator[i]=df_estimator[i]/df_estimator[i].max()*100
            else:
                df_estimator[i]=df_estimator[i].min()/df_estimator[i]*100


        angles = [n / float(N) * 2 * math.pi for n in range(N)]
        angles += angles[:1]

    
        # initialise the spider plot
        pl.figure(figsize=(5,5), )#dpi=72)
        ax = pl.subplot(111, polar=True)
        
        # if you want the first axis to be on top:
        ax.set_theta_offset(math.pi / 2)
        ax.set_theta_direction(-1)
        
        # Draw one axe per variable + add labels labels yet
        pl.xticks(angles[:-1], categories, color='k')
    
        # Draw ylabels
        ax.set_rlabel_position(0)
        pl.ylim(0,108)
        ax.tick_params(axis='y', colors='grey',  grid_linestyle='--', size=7)
        ax.tick_params(axis='x', colors='grey',  grid_linestyle='--', size=7)
        
        for i in range(len(df_estimator)):
            values=df_estimator.iloc[i].values.flatten().tolist()
            values += values[:1]
            ax.plot(angles, values, linewidth=2, linestyle='solid', marker='o', label=df_estimator.index[i])
            ax.fill(angles, values,alpha=0.02)# 'w', alpha=0)

        # Add legend
        #pl.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
        pl.title(f, y=1.1,)
        #pl.legend(loc=0, bbox_to_anchor=(1.12, 0.7), title=r"\textbf{"+d+"}", fancybox=True)
        pl.legend(loc=0, bbox_to_anchor=(1.12, 1.0), title=r"{"+d+' - '+o+"}", fancybox=True)

        fn = basename+'radarchart_'+str(f)+'_'+str(d)+'_'+str(o)+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        pl.savefig(fn,  bbox_inches='tight', dpi=300)

        pl.show()
        tex_dic['radar_fig'].append(fn)

        
#sys.exit()
#%%    

for(d,df) in C1.groupby('Dataset'):
    # https://github.com/pog87/PtitPrince/blob/master/RainCloud_Plot.ipynb
    n_estimators = df['Estimator'].unique().shape[0]
    ds=df['Output'].unique(); ds.sort()
    hs=df['Estimator'].unique(); hs.sort(); #hs=np.concatenate([hs[hs!=ref_estimator],hs[hs==ref_estimator]])
    #sns.set(font_scale=2.5)
    for kind in ['bar',]:#'box', 'violin']:
        for m in metrics:
            kwargs={'edgecolor':"k", 'capsize':0.05, 'alpha':0.95, 'ci':'sd', 'errwidth':1.0, 'dodge':True, 'aspect':1, 'legend':None, } if kind=='bar' else {'notch':0, 'ci':'sd','aspect':1.0618,}
    #        sns.catplot(x='Dataset', y='R$^2$', data=C, hue='Phase', kind='bar', col='Estimator')
    #        g=sns.catplot(x='Dataset', y=m, col='Estimator', data=C, 
    #                       kind=kind, sharey=False, hue='Phase', 
    #                       **kwargs,);
    #        g=sns.catplot(col='Dataset', y=m, hue='Estimator', data=C, 
    #                       kind=kind, sharey=False, x='Phase', 
    #                       **kwargs,);
            if kind=='bar':
                g=sns.catplot(x='Output', y=m, hue='Estimator',  
                              #data=df[df['Phase']!='TEST'], 
                              data=df, col='Phase',
                              order=ds, hue_order=hs, kind=kind, sharey=False,  
                              #col_wrap=2, palette=palette_color_1,
                              **kwargs,)            
            elif kind=='box':
                g=sns.catplot(col='Output', y=m, hue='Estimator', x='Phase', 
                              #order=ds, hue_order=hs,
                            #data=df[df['Phase']!='TEST'],  legend=False,
                            #data=df[df['Phase']!='TEST'], 
                              data=df, legend=False,
                              kind=kind, sharey=False, #col_wrap=2,                       
                              **kwargs,)
            elif kind=='violin':
                g=sns.catplot(x='Output', y=m, hue='Estimator', col='Phase', 
                              #data=df[df['Phase']!='TEST'], 
                              #order=ds, hue_order=hs,
                              data=df, 
                              scale="count", #inner="quartile", 
                              count=0, legend=False,
                              kind=kind, sharey=False,  #col_wrap=2,                       
                              **kwargs,)
            else:
                pass
            
            #g.despine(left=True)
            fmtx='%2.3f'
            for ax in g.axes.ravel():
                ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=00,)# fontdict={'fontsize':17})
                if kind=='bar':
                    ax.set_ylim([0, 1.15*ax.get_ylim()[1]])
                    ax.set_xlabel(None); #ax.set_ylabel(m);
                    _h=[]
                    for p in ax.patches:
                        _h.append(p.get_height())
                    
                    _h=np.array(_h)
                    _h=_h[~np.isnan(_h)]
                    _h_max = np.max(_h)
                    for p in ax.patches:
                        _h= 0 if np.isnan(p.get_height()) else p.get_height()
                        p.set_height(_h)                
                        ax.text(
                                x=p.get_x() + p.get_width()/2., 
                                #y=1.04*p.get_height(), 
                                y=0.02*_h_max+p.get_height(), 
                                s=fmtx % p.get_height() if p.get_height()>0 else None, 
                                #fontsize=16, 
                                color='black', ha='center', 
                                va='bottom', rotation=90, weight='bold',
                                )
                pl.legend(bbox_to_anchor=(1.20, 0.5), loc=10, borderaxespad=0., ncol=1, fontsize=14, title=r"{"+d+' - '+o+"}", fancybox=True ) 
                #pl.legend(loc=0, ncol=n_estimators, borderaxespad=0.,)

            fn = basename+'cmpmet_'+d+'_'+m.lower()+'_'+kind+'.png'
            fn = re.sub('\^','', re.sub('\$','',fn))
            fn = re.sub('\(','', re.sub('\)','',fn))
            fn = re.sub(' ','_', re.sub('\/','',fn))
            fn = re.sub('-','_', re.sub('\<','_',fn)).lower()
            print(fn)
            pl.savefig(fn,  bbox_inches='tight', dpi=300)
                    
            pl.show()
            tex_dic['comp_fig'].append(fn)

#sys.exit()
#%%



#%%
stations = C['Dataset'].unique()
stations.sort()
colors={}
kolors=['r', 'darkgreen', 'b', 'm',  'darkorange','c','y', 'olive',  'brown', 'darkslategray', ]
for i, j in zip(stations,kolors): 
    colors[i]=j


for type_plot in ['taylor', ]:
    for (d,o,p,), df in C.groupby(['Dataset','Output','Phase',]):
      if p!='TRAIN':
      #if e!= ref_estimator:  
        #if '-FS' or 'BRF-' in e:
        print ('='*80+'\n'+p+' - '+d+' - '+str(o)+'\n'+'='*80+'\n')
        ref=df.iloc[0]['y_true']    
        est=df['Estimator'].unique(); label=dict(zip(est,kolors[:len(est)]))
        n_estimators = len(df['Estimator'].unique())
        
        k=0
        pl.figure(figsize=[7.5,7.5])
        for e, df1 in df.groupby('Estimator'):    
            overlay='on' if k>0 else 'off'
            taylor_stats=[{'sdev':np.std(ref), 'crmsd':0, 'ccoef':1,  
                            'label':'Observation', 'bias':1, 'rmsd':0}]
            
            for i in range(len(df1)):
                pred=df1.iloc[i]['y_pred']
                ts=sm.taylor_statistics(pred,ref,'data')
                taylor_stats.append({'sdev':ts['sdev'][1], 'crmsd':ts['crmsd'][1], 
                                      'ccoef':ts['ccoef'][1],  'label':e, 
                                      'bias':sm.bias(pred, ref),
                                      'rmsd':sm.rmsd(pred, ref),                                 
                                      })
    
            taylor_stats = pd.DataFrame(taylor_stats)
            if type_plot=='taylor':
                sm.taylor_diagram(taylor_stats['sdev'].values, 
                              taylor_stats['crmsd'].values, 
                              taylor_stats['ccoef'].values,
                              markercolor =kolors[k], alpha = 0.00,
                              markerSize = 20, rmsLabelFormat='0:.2f',
                              colSTD='k', colRMS='k', colCOR='k',
                              overlay = overlay, 
                              markerLabel = label)
            elif type_plot=='target':
                sm.target_diagram(taylor_stats['bias'].values, 
                              taylor_stats['crmsd'].values, 
                              taylor_stats['rmsd'].values,
                              markercolor =kolors[k], alpha = 0.0,
                              markerSize = 4, circleLineSpec = 'k--',
                              #circles = [1000, 2000, 3000],
                              overlay = overlay, markerLabel = label)
            else:
                sys.exit('Plot type '+type_plot+' uNdefined')
                
            k+=1

        pl.title(d)             
        fn = basename+''+type_plot+'_diagram'+'__'+d+'__'+p+'__'+o+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('\\\\','', re.sub('x.','x',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        fn = fn.lower()
        print(fn)
        pl.savefig(fn, #transparent=True, optimize=True,
                   bbox_inches='tight', dpi=300)        
        pl.show()
    
# #sys.exit()
#%%
stations = C['Dataset'].unique()
stations.sort()
colors={}
for i, j in zip(stations,['r', 'darkgreen', 'b', 'm', 'c','y', 'olive',  'darkorange', 'brown', 'darkslategray', ]): 
    colors[i]=j
    
v_ref = 'RMSE'
v_aux = 'MAE'
k = -1



for (e,d,o,p,), df in C.groupby(['Estimator','Dataset','Output','Phase',]):
  if p!='TRAIN':
  #if e!= ref_estimator:  
    #if '-FS' or 'BRF-' in e:
    print ('='*80+'\n'+p+' - '+d+' - '+e+' - '+str(o)+'\n'+'='*80+'\n')
    
    k = df[v_ref].idxmin()
    aux = df.loc[k] 
    pl.figure(figsize=(4,4))
    ax = sns.regplot(x="y_true", y="y_pred", data=aux, ci=0.95, 
                      line_kws={'color':'black'}, 
                      scatter_kws={'alpha':0.85, 'color':colors[d], 's':100},
                      #label='WI'+' = '+fmt(aux['WI']),
                      #label='R'+' = '+fmt(aux['R']),
                      label='R$^2$'+' = '+fmt(aux['R$^2$']),
                      )
    #ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(left    = aux['y_true'].min(), right    = 1.1*aux['y_true'].max() )
    ax.set_ylim(bottom  = aux['y_true'].min(), top      = 1.1*aux['y_true'].max() )
    ax.set_title(d+' -- '+e+' ({\\bf '+p+'}) '+'\n'+v_ref+' = '+fmt(df[v_ref][k]))
    ax.set_title(d+' -- '+e+' ('+p+') '+'\n'+v_ref+' = '+fmt(df[v_ref][k])+', '+v_aux+' = '+fmt(df[v_aux][k]))
    ax.set_xlabel('Measured   '+aux['Output'])
    ax.set_ylabel('Predicted  '+aux['Output'])
    ax.set_yticklabels(labels=ax.get_yticks(), rotation=0)
    ax.set_xticklabels(labels=ax.get_xticks(), rotation=0)
    ax.set_aspect(1)
    ax.legend(frameon=False, markerscale=0, loc=0)
    fn = basename+'scatter'+'_bstmdl_'+'__'+e+'__'+d+'__'+p+'.png'
    fn = re.sub('\^','', re.sub('\$','',fn))
    fn = re.sub('\(','', re.sub('\)','',fn)) 
    fn = re.sub(' ','_', re.sub('\/','',fn))
    fn = re.sub('\\\\','', re.sub('x.','x',fn))
    fn = re.sub('-','_', re.sub('\/','',fn)).lower()
    fn = fn.lower()
    #print(fn)
    pl.savefig(fn, #transparent=True, optimize=True,
               bbox_inches='tight', dpi=300)
    
    tex_dic['bstmdlsct_fig'].append(fn)   

    pl.show()
#%%
# variaton plots, hydrograms
# https://seaborn.pydata.org/generated/seaborn.lineplot.html
stations = C['Dataset'].unique()
stations.sort()
colors={}
for i, j in zip(stations,['r', 'darkgreen', 'b', 'm', 'c','y', 'olive',  'darkorange', 'brown', 'darkslategray', ]): 
    colors[i]=j
    
v_ref = 'RMSE'
v_aux = 'MAE'
k = -1



for (d,o,p,), df1 in C.groupby(['Dataset','Output','Phase',]):
  if p!='TRAIN':
  #if e!= ref_estimator:  
    #if '-FS' or 'BRF-' in e:
    print ('='*80+'\n'+p+' - '+d+' - '+' - '+str(o)+'\n'+'='*80+'\n')
    
    tab_best_models=pd.DataFrame()
    for e, df in df1.groupby('Estimator'):
        k = df[v_ref].idxmin()
        aux = df.loc[k] 
        xrange=pd.date_range(start="2001-01-01", periods=len(aux['y_true']), freq="m", normalize=True)
        xrange=range(len(aux['y_true']))
        aux['Month']    = xrange
        aux['Observed'] = aux['y_true']
        aux['Predicted']= aux['y_pred']
        print(e)
        #tab_best_models['Case']=d
        #tab_best_models['Month']=aux['Month']
        tab_best_models['Observed']=aux['y_true']
        tab_best_models[e]=aux['y_pred']
        tab_best_models.index=aux['Month']
        
        fn='table_best_models_'+'__'+d+'__'+p+'.csv'; fn=re.sub(' ','_',fn).lower()
        tab_best_models.to_csv(path_or_buf=fn, sep=';', index=False)
        tab_best_models.to_excel(fn.replace('.csv', '.xlsx'), sheet_name='Station 2 best results', index=False)
        
        aux3=pd.DataFrame(np.c_[aux['y_true'],aux['y_pred'],], columns=['Observed', e], 
                      index=xrange)   

        #aux3['GEP2']=gep2
        
        pl.figure()#figsize=(12,4))
        id_var='Sample'
        aux3[id_var]=aux3.index
        target= o#'$Q_t$'

    
    
        aux4=aux3.melt(id_vars=id_var)
        aux4['Estimator']=aux4['variable']
        aux4[target]=aux4['value']
        ax=sns.lineplot(x=id_var, y=target, hue='Estimator',style='Estimator', data=aux4, markers=True, dashes=False, lw=2)
        ax.legend(frameon=True, markerscale=0, loc=2, bbox_to_anchor=(1.01, 1.0))
        ax.set_title(d+':'+e)
        ax.set_title(d+' -- '+e+' ('+p+') '+' -- '+v_ref+' = '+fmt(df[v_ref][k])+', '+v_aux+' = '+fmt(df[v_aux][k]))
        ax.grid()

        fn = basename+'variation_'+'_bstmdl_'+e+'__'+d+'__'+p+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn)) 
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('\\\\','', re.sub('x.','x',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        fn = fn.lower()
        #print(fn)
        pl.savefig(fn, #transparent=False, optimize=True, 
                   bbox_inches='tight', dpi=300)
            
        tex_dic['bstmdlvar_fig'].append(fn)   

        pl.show()  
#%%
# for (d,o,p,), df1 in C.groupby(['Dataset','Output','Phase',]):
#  if p!='TRAIN':
#   #if e!= ref_estimator:  
#    #if '-FS' or 'BRF-' in e:
#     print ('='*80+'\n'+p+' - '+d+' - '+' - '+str(o)+'\n'+'='*80+'\n')
    
#     for e, df in df1.groupby('Estimator'):
#         tab_model=pd.DataFrame()
#         for k in range(len(df)):
#             aux = df.iloc[k]
#             xrange=pd.date_range(start="2001-01-01", periods=len(aux['y_true']), freq="m", normalize=True)
#             aux['Month']    = xrange
#             aux['Observed'] = aux['y_true']
#             aux['Predicted']= aux['y_pred']
#             #tab_best_models['Case']=d
#             #tab_best_models['Month']=aux['Month']
#             tab_model['Observed']=aux['y_true']
#             tab_model['Run '+str(k)]=aux['y_pred']
#             tab_model.index=aux['Month']
            
#         fn='table_model_'+'__'+d+'__'+e+'.csv'; fn=re.sub(' ','_',fn).lower()
#         #tab_model.to_csv(path_or_buf=fn, sep=';', index=False)
#         tab_model.to_excel(fn.replace('.csv', '.xlsx'), sheet_name='Station 2 best results', index=False)
        
# #%% 
#     pl.figure(figsize=(12,4))
#     id_var='Year'

#     tab_best_models[id_var]=tab_best_models.index
#     target='$Q_t$'
    
#     aux2=tab_best_models.melt(id_vars=id_var)
#     aux2['Estimator']=aux2['variable']
#     aux2[target]=aux2['value']
#     ax=sns.lineplot(x=id_var, y=target, hue='Estimator', data=aux2,)
#     #ax.set_xlim(bottom  = aux2[id_var].min(), top      = 1.0*aux2[id_var].max() )
#     #ax.set_ylim(bottom  = aux2[target].min(), top      = 1.0*aux2[target].max() )
#     ax.legend(frameon=True, markerscale=0, loc=2, bbox_to_anchor=(1.01, 1.0))
#     ax.set_title(d)
#     ax.grid()

#     fn = basename+'variation_comparison_'+'_best_model_'+'__'+d+'__'+p+'.png'
#     fn = re.sub('\^','', re.sub('\$','',fn))
#     fn = re.sub('\(','', re.sub('\)','',fn)) 
#     fn = re.sub(' ','_', re.sub('\/','',fn))
#     fn = re.sub('\\\\','', re.sub('x.','x',fn))
#     fn = re.sub('-','_', re.sub('\/','',fn)).lower()
#     fn = fn.lower()
#     #print(fn)
#     pl.savefig(fn, transparent=False, optimize=True, bbox_inches='tight', dpi=300)
    
#     pl.show()
# #%%
# #for (p,e,d,o), df in C.groupby(['Phase','Estimator','Dataset','Output']):
# # if p!='TRAIN':
# #  if e!= ref_estimator:  
# #    print ('='*80+'\n'+d+' - '+e+' - '+str(o)+'\n'+'='*80+'\n')
# #    aux={}
# #    par = pd.DataFrame(list(df['Parameters']))
# #    if e=='ANN':
# #        par['Layer Sizes']=[len(j) for j in par['hidden_layer_sizes']]
# #        #g=sns.catplot(hue='activation', x='Layer Sizes', data=par, kind='count', aspect=0.618)
# #        g=sns.catplot(x='activation', hue='Layer Sizes', data=par, kind='count', aspect=0.618)
# #        for p in g.ax.patches:
# #                g.ax.annotate('{:.0f}'.format(p.get_height()),
# #                            (p.get_x()*1.0, p.get_height()+.1), fontsize=12)
# #        
# #    par.columns = [replace_names(i) for i in par.columns]
# #    if e!= 'ANN':
# #     for t in par: 
# #        print(d,e,o,t,type(par[t]), par[t].dtype)       
# #        if par[t].dtype=='float64' or par[t].dtype=='int64':
# #            #pl.figure(figsize=(1,4))
# #            g = sns.catplot(x=t, data=par, kind='box', orient='h', notch=0, )#palette='Blues_r', )# width=0.1)
# #            xmin, xmax = g.ax.get_xlim()
# #            g.ax.set_xlim(left=0, right=xmax)
# #            g.ax.set_xlabel(d+' -- '+e+': Parameter '+t)
# #            g.fig.tight_layout()
# #            g.fig.set_figheight(0.50)
# #            pl.xticks(rotation=45)
# #            #g.ax.set_title(d+' - '+e)
# #            #xlabels = ['{:,.2g}'.format(x) for x in g.ax.get_xticks()/1000]
# #            #g.set_xticklabels(xlabels)
# #            pl.show()
# #        if par[t].dtype=='int64':
# #            par[t] = [ str(i) if type(i)==list or type(i)==tuple or i==None else i for i in par[t] ]
# #            #par[t] = [replace_names(j) for j in par[t]]
# #            g = sns.catplot(x=t, data=par, kind='count', palette=palette_color, aspect=0.618)
# #            ymin, ymax = g.ax.get_ylim()
# #            g.ax.set_ylim(bottom=0, top=ymax*1.1)
# #            pl.ylabel(u'Frequency')
# #            #if t=='n_hidden' or 'activation_func':    
# #            pl.xticks(rotation=90)               
# #            for p in g.ax.patches:
# #                g.ax.annotate('{:.0f}'.format(p.get_height()),
# #                            (p.get_x()*1.0, p.get_height()+.1), fontsize=16)
# #                
# #            pl.show()
# #            
# ##        elif type(par[t].values[0])==str: 
# ##            par[t] = [ str(i) if type(i)==list or type(i)==tuple or i==None else i for i in par[t] ]
# ##            par[t] = [replace_names(j) for j in par[t]]
# ##            g = sns.catplot(x=t, data=par, kind='count', palette=palette_color, aspect=0.618)
# ##            ymin, ymax = g.ax.get_ylim()
# ##            g.ax.set_ylim(bottom=0, top=ymax*1.1)
# ##            pl.ylabel(u'Frequency')
# ##            #if t=='n_hidden' or 'activation_func':    
# ##            pl.xticks(rotation=90)               
# ##            for p in g.ax.patches:
# ##                g.ax.annotate('{:.0f}'.format(p.get_height()),
# ##                            (p.get_x()*1.0, p.get_height()+.1), fontsize=12)
# #        else:
# #            pass
# #
# #        #pl.xlabel('')
# #        #pl.title(e+''+': '+replace_names(t), fontsize=16)
# #       # pl.show()
            
# #%%
# #for (e,o), df in C.groupby(['Estimator','Output']):
# #  if e!=ref_estimator:  
# #    print ('='*80+'\n'+e+' - '+o+'\n'+'='*80+'\n')
# #    aux={}
# #    par = pd.DataFrame(list(df['Parameters']))
# #    par=par.melt()
# #    par['variable'] = [replace_names(i) for i in par['variable'].values]
# #    #print(par)     
# #    for p1, df5 in par.groupby('variable'):
# #        if type(df5['value'].values[0])!=str and type(df5['value'].values[0])!=bool:
# #            kwargs={'capsize':0.05, 'ci':'sd', 'errwidth':1, 'dodge':True, 'aspect':2.5}
# #            fig=sns.catplot(x='variable', y='value', data=df5, kind='bar', **kwargs)
# #            fmt='%1.0f' if type(df5['value'].values[0])==int else '%2.3f'
# #            #fmt='%1.0f' if p1=='HL' else fmt
# #            for ax in fig.axes.ravel():
# #                for p in ax.patches:
# #                    ax.set_ylabel(p1); ax.set_xlabel('Day')
# #                    ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
# #                    ax.text(
# #                                p.get_x() + p.get_width()/3., 
# #                                1.001*p.get_height(), 
# #                                fmt % p.get_height(), 
# #                                fontsize=12, color='black', ha='center', 
# #                                va='bottom', rotation=90, #weight='bold',
# #                            )
# #        else:
# #            kwargs={'dodge':True, 'aspect':0.618}
# ##            fig=sns.catplot(data=df5,x='value', kind='count', **kwargs)   
# ##            for ax in fig.axes.ravel():
# ##                #ax.set_ylim([0, 1.06*ax.get_ylim()[1]])
# ##                #t=str(ax.get_title()); ax.set_ylabel(t)
# ##                #ax.set_title('')
# ##                s1,s2= ax.get_title().split('|')
# ##                ax.set_title(s2); ax.set_ylabel(s1) ; ax.set_xlabel('') 
# ##                for p in ax.patches:
# ##                    p.set_height( 0 if np.isnan(p.get_height()) else p.get_height() )
# ##                    ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
# ##                    ax.text(
# ##                                p.get_x() + p.get_width()/2., 
# ##                                1.001*p.get_height(), 
# ##                                '%1.0f' % p.get_height(), 
# ##                                fontsize=16, color='black', ha='center', 
# ##                                va='bottom', rotation=0, #weight='bold',
# ##                            )
# #
# #
# ##        pl.xlabel('Day'); pl.ylabel(p1) 
# ##        pl.title(s)
# #        
# ##        fn = basename+'_parameter_'+str(p1)+'_estimator_'+reg.lower()+'_'+'_distribution'+'.png'
# ##        #fig = ax.get_figure()
# ##        pl.savefig(re.sub('\\\\','',re.sub('\^','', re.sub('\$','',fn) ) ),  bbox_inches='tight', dpi=300)
# ##
# ##        pl.show()
# #    
# #%%
# n=[]
# for a in C['Active Variables']:
#     b=a.replace(' ','').split(',')
#     b=[replace_names(i) for i in b]
#     n.append(', '.join(b))

# C['Active Variables']=n    
# #%%    
# #from itertools import combinations
# #kind='count'
# #for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):  
# #  if p!= 'TRAIN':  
# #    if e!= ref_estimator:
# #      if '-FS' or 'BRF-' in e:         
# #        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
# #        print('Number of sets: ','for ', e, ' = ', df['Active Variables'].unique().shape)
# #        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.618, 'legend':None, } if kind=='count' else None
# #        n=[]
# #        for a in df['Active Variables']:
# #            for i in a.replace(' ','').split(','):
# #                #v=i.replace(' ','')
# #                #n.append(replace_names(v))
# #                n.append(i)
# #        
# #        n=[]
# #        for a in df['Active Variables']:
# #            b=a.replace(' ','').split(',')
# #            #b=[replace_names(i) for i in b]
# #            for k in range(len(b)):
# #                for i in combinations(b,k+1):
# #                    n.append({'set':', '.join(i), 'order':k+1, 'count':1})
# #
# #        P=pd.DataFrame(data=n)
# #        Q=P.groupby(['set']).agg(np.sum)
# #        Q.sort_values(by='count', axis=0, ascending=False, inplace=True)
# #
# #        for order, dfo in P.groupby(['order']):
# #            g=sns.catplot(x='set', data=dfo, kind='count',
# #                          order = dfo['set'].value_counts().index,
# #                          aspect=3,
# #                          #**kwargs,
# #                          )
# #            g.ax.set_xticklabels(labels=g.ax.get_xticklabels(),rotation=90)
# #            g.ax.set_title(e+': Order = '+str(order))
# #            pl.show()
                    
#%%
kind='count'
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  if p== 'TRAIN':
    #if e!= ref_estimator:
      if '-FS' or 'BRF-' in e:
        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.618, 'legend':None, } if kind=='count' else None
        n=[]
        for a in df['Act. Var.']:
            for i in a.replace(' ','').split(','):
                #v=i.replace(' ','')
                #n.append(replace_names(v))
                n.append(i)

        #n = [replace_names(i) for i in n]
        P=pd.DataFrame(data=n, columns=['Variable'])
        P['count']=1
        g=sns.catplot(x='Variable', data=P, kind='count',
                      order = P['Variable'].value_counts().index,
                      **kwargs,
                      )
        #g.set_xticklabels(labels=g.ax.get_xticklabels(), rotation=90)
        g.ax.legend(title=e)#labels=[e])
        fmtx='%d'
        for ax in g.axes.ravel():
            ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
            ax.set_ylabel('Count')
            ax.set_xlabel('Feature')
            if kind=='count':
                #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                #ax.set_xlabel('Day'); #ax.set_ylabel(m);
                _h=[patch.get_height() for patch in ax.patches]

                _h=np.array(_h)
                _h=_h[~np.isnan(_h)]
                _h_max = np.max(_h)
                for patch in ax.patches:
                    _h= 0 if np.isnan(patch.get_height()) else patch.get_height()
                    patch.set_height(_h)
                    ax.text(
                            x=patch.get_x() + patch.get_width()/2.,
                            #y=1.04*patch.get_height(),
                            y=0.02*_h_max+patch.get_height(),
                            s=fmtx % patch.get_height() if patch.get_height()>0 else None,
                            #fontsize=16,
                            color='black', ha='center',
                            va='bottom', rotation=90, weight='bold',
                            )

        fn = basename+'active_features_distribution_'+e+'__'+kind+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        #print(fn)
        pl.savefig(fn,  bbox_inches='tight', dpi=300)

        pl.show()
        tex_dic['actvar_fig'].append(fn)   

        #--


#%%
kind='box'
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):  
  if p== 'TRAIN':  
    #if e!= ref_estimator:
      if ('-FS' or 'BRF-') in e:
        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        kind='count'
        kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.2, 'legend':None, } if kind=='count' else None
        g=sns.catplot(x='Active Variables', col='Estimator', hue='Phase', data=df, 
                                #order=ds, hue_order=hs, 
                                kind=kind, sharey=False, 
                                order = df['Active Variables'].value_counts().index,
                                #col_wrap=2, palette=palette_color_1,
                                **kwargs,
                                )                    
        #g.despine(left=True)
        #g.ax.legend(title=e)#labels=[e])
        fmtx='%d'
        for ax in g.axes.ravel():
            ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
            ax.set_xlabel('Active Features')
            ax.set_ylabel('Count')
            if kind=='count':
                #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                #ax.set_xlabel('Day'); #ax.set_ylabel(m);
                _h=[]
                for patch in ax.patches:
                    _h.append(patch.get_height())
                 
                _h=np.array(_h)
                _h=_h[~np.isnan(_h)]
                _h_max = np.max(_h)
                for patch in ax.patches:
                    _h= 0 if np.isnan(patch.get_height()) else patch.get_height()
                    patch.set_height(_h)                
                    ax.text(
                            x=patch.get_x() + patch.get_width()/2., 
                            #y=1.04*patch.get_height(), 
                            y=0.02*_h_max+patch.get_height(), 
                            s=fmtx % patch.get_height() if patch.get_height()>0 else None, 
                            #fontsize=16, 
                            color='black', ha='center', 
                            va='bottom', rotation=90, weight='bold',
                            )
            #pl.legend(bbox_to_anchor=(-0.00, 1.2), loc=10, borderaxespad=0., ncol=n_estimators, fontsize=16, ) 
            #pl.legend(bbox_to_anchor=(0.80, 0.8), loc=10, ncol=n_estimators, borderaxespad=0.,)
            
        fn = basename+'active_features_sets'+'_'+e+'__'+kind+'.png'
        fn = re.sub('\^','', re.sub('\$','',fn))
        fn = re.sub('\(','', re.sub('\)','',fn))
        fn = re.sub(' ','_', re.sub('\/','',fn))
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        #print(fn)
        pl.savefig(fn,  bbox_inches='tight', dpi=300)
                
        pl.show()

#%%
# kind='box'
# for (p,d,o), df in C.groupby(['Phase','Dataset','Output']):
#   #df = df[df['Estimator']!=ref_estimator]  
#   if p!= 'TRAIN':
#       if len(df)>0:
#         print (p+'\t'+d+'\t\t'+'\t'+str(len(df)))
#         kind='count'
#         kwargs={'edgecolor':"k", 'alpha':0.95, 'dodge':True, 'aspect':1.2, 'legend':None, } if kind=='count' else None
#         g=sns.catplot(x='Active Variables', col='Estimator', hue='Phase', data=df, 
#                                 #order=ds, hue_order=hs, 
#                                 kind=kind, sharey=False, 
#                                 order = df['Active Variables'].value_counts().index,
#                                 #col_wrap=2, palette=palette_color_1,
#                                 **kwargs,
#                                 )                    
#         #g.despine(left=True)
#         #g.ax.legend(title=e)#labels=[e])
#         fmtx='%d'        
#         for ax in g.axes.ravel():
#             xticklabels=[]
#             for xticklabel, patch in zip(ax.get_xticklabels(),ax.patches):
#                 print(patch.get_height(), xticklabel)
#                 if patch.get_height()>0:
#                     xticklabels.append(xticklabel)
            
#             ax.set_xticklabels(labels=xticklabels,rotation=90)
#             ax.set_xlabel('Active Features')
#             ax.set_ylabel('Count')
#             if kind=='count':
#                 #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
#                 #ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
#                 #ax.set_xlabel('Day'); #ax.set_ylabel(m);
#                 _h=[]
#                 for patch in ax.patches:
#                     _h.append(patch.get_height())
                 
#                 _h=np.array(_h)
#                 _h=_h[~np.isnan(_h)]
#                 _h_max = np.max(_h)
#                 for patch in ax.patches:
#                     _h= 0 if np.isnan(patch.get_height()) else patch.get_height()
#                     patch.set_height(_h)                
#                     ax.text(
#                             x=patch.get_x() + patch.get_width()/2., 
#                             #y=1.04*patch.get_height(), 
#                             y=0.02*_h_max+patch.get_height(), 
#                             s=fmtx % patch.get_height() if patch.get_height()>0 else None, 
#                             #fontsize=16, 
#                             color='black', ha='center', 
#                             va='bottom', rotation=90, weight='bold',
#                             )
#             #pl.legend(bbox_to_anchor=(-0.00, 1.2), loc=10, borderaxespad=0., ncol=n_estimators, fontsize=16, ) 
#             #pl.legend(bbox_to_anchor=(0.80, 0.8), loc=10, ncol=n_estimators, borderaxespad=0.,)
#             #pl.legend()
            
#         fn = basename+'active_features_sets'+'_'+e+'__'+kind+'.png'
#         fn = re.sub('\^','', re.sub('\$','',fn))
#         fn = re.sub('\(','', re.sub('\)','',fn))
#         fn = re.sub(' ','_', re.sub('\/','',fn))
#         fn = re.sub('-','_', re.sub('\/','',fn)).lower()
#         #print(fn)
#         pl.savefig(fn,  bbox_inches='tight', dpi=300)
                
#         pl.show()

#%%
# collect average number of variables
num_var_dataset=[]
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  if p== 'TRAIN':  
  #if e!= ref_estimator:
      if ('-FS' or 'BRF-') in e:
         for k in range(len(df)):
             aux=df.iloc[k]
             n_var=len(aux['Active Variables'].replace(' ','').split(','))
             dic={#'Phase':p, 
                  'Estimator':e, 
                  'Dataset':d,
                  'Total No. Variables':n_var,
                  }
             num_var_dataset.append(dic)

if len(num_var_dataset)>0:
    num_var_dataset=pd.DataFrame(num_var_dataset)#.drop_duplicates()
    #num_var_dataset=dict(num_var_dataset.values)
    
    num_var_dataset[['Total No. Variables']].value_counts().plot(kind='bar')

#%%
# var_table=[]
# for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
#   if p== 'TRAIN':  
#   #if e!= ref_estimator:
#       if ('-FS' or 'BRF-') in e:
#         #print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        
#         for k in range(len(df)):
#             aux=df.iloc[k]
#             n_var=len(aux['Active Variables'].replace(' ','').split(','))
#             dic={'Phase':p, 'Dataset':d, 'Estimator':e, 'No. Selected Variables':n_var,
#                  'Total no. Variables':num_var_dataset[d], }
#             var_table.append(dic)


# var_table=pd.DataFrame(var_table)
      
# sel_var_table_std=var_table.groupby(['Phase','Estimator','Dataset',]).agg(np.std)
# sel_var_table_mean=var_table.groupby(['Phase','Estimator','Dataset',]).agg(np.mean)
# sel_var_table_mean['Std. no. Selected Variables']=sel_var_table_std['No. Selected Variables'].values
# print(sel_var_table_mean)

# fn='sel_var_table_mean.tex'
# cpt='Average number os selected features'
# sel_var_table_mean.to_latex(buf=fn, index=True, escape=False, label=fn, caption=cpt,)

#%%
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  if p!= 'TRAIN':  
  #if e!= ref_estimator:
      if ('-FS' or 'BRF-') in e:
        print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
        #aux={}
        #epar = pd.DataFrame(list(df['Parameters']))
        for kind in ['bar',]:
            for m in metrics:
                kwargs={'edgecolor':"k", 'capsize':0.05, 'alpha':0.95, 'ci':'sd', 'errwidth':1, 'dodge':True, 'aspect':3.0618, 'legend':None, } if kind=='bar' else {'notch':0, 'ci':'sd','aspect':1.0618,}
        #        sns.catplot(x='Dataset', y='R$^2$', data=C, hue='Phase', kind='bar', col='Estimator')
        #        g=sns.catplot(x='Dataset', y=m, col='Estimator', data=C, 
        #                       kind=kind, sharey=False, hue='Phase', 
        #                       **kwargs,);
        #        g=sns.catplot(col='Dataset', y=m, hue='Estimator', data=C, 
        #                       kind=kind, sharey=False, x='Phase', 
        #                       **kwargs,);
                if kind=='bar':
                    g=sns.catplot(x='Active Variables', y=m, hue='Estimator', row='Phase', data=df, 
                                #order=ds, hue_order=hs, 
                                kind=kind, sharey=False,  
                                #col_wrap=2, palette=palette_color_1,
                                **kwargs,)                    
                else:
                    pass
                
                #g.despine(left=True)
                fmtx='%2.3f'
                for ax in g.axes.ravel():
                    ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90)
                    if kind=='bar':
                        ax.set_ylim([0, 1.21*ax.get_ylim()[1]])
                        #ax.set_xlabel('Day'); #ax.set_ylabel(m);
                        _h=[]
                        for p in ax.patches:
                            _h.append(p.get_height())
                         
                        _h=np.array(_h)
                        _h=_h[~np.isnan(_h)]
                        _h_max = np.max(_h)
                        for p in ax.patches:
                            _h= 0 if np.isnan(p.get_height()) else p.get_height()
                            p.set_height(_h)                
                            ax.text(
                                    x=p.get_x() + p.get_width()/4., 
                                    #y=1.04*p.get_height(), 
                                    y=0.02*_h_max+p.get_height(), 
                                    s=fmtx % p.get_height() if p.get_height()>0 else None, 
                                    #fontsize=16, 
                                    color='black', ha='center', 
                                    va='bottom', rotation=90, weight='bold',
                                    )
                    #pl.legend(bbox_to_anchor=(-0.00, 1.2), loc=10, borderaxespad=0., ncol=n_estimators, fontsize=16, ) 
                    pl.legend(bbox_to_anchor=(0.80, 1.0), loc=10, ncol=n_estimators, borderaxespad=0.,)
                    
                fn = basename+'active_features'+'_metric_'+m.lower()+'_'+kind+'.png'
                fn = re.sub('\^','', re.sub('\$','',fn))
                fn = re.sub('\(','', re.sub('\)','',fn))
                fn = re.sub(' ','_', re.sub('\/','',fn))
                fn = re.sub('-','_', re.sub('\/','',fn)).lower()
                #print(fn)
                pl.savefig(fn,  bbox_inches='tight', dpi=300)
                        
                pl.show()

    
#%%    

# remove duplicates fom dic
for k in tex_dic.keys():
    x = tex_dic[k]
    v=list(dict.fromkeys(x))
    tex_dic[k]=v

basetex=tex_dic['dir'][0]; 
os.system('mkdir  -p '+basetex)    

baseimg='img/'
os.system('mkdir  -p '+basetex+baseimg)    

tex =""
tex+='''
\\documentclass[a4paper,10pt]{article}
\\usepackage[utf8]{inputenc}
\\usepackage{booktabs}
\\usepackage{graphicx}
\\usepackage{tabularx}
\\usepackage{algorithm2e}
\\usepackage{amsmath,mathptmx,amssymb}
\\usepackage{bm}
\\usepackage{algorithm2e}
\\usepackage[sort,comma]{natbib}
\\usepackage[bookmarksnumbered=true]{hyperref} 
\\hypersetup{
    colorlinks = true,
    linkcolor = blue,
    anchorcolor = blue,
    citecolor = blue,
    filecolor = blue,
    urlcolor = blue
    }
    
%opening
\\title{}
\\author{}
\\date{}

\\begin{document}

\\maketitle

\\begin{abstract}

\\end{abstract}


%----------------------------------------------------------------
\\section{Introduction}
%----------------------------------------------------------------

\\subsection{Research background}
\\subsection{Literature review}
\\subsection{Research motivation}
\\subsection{Research objectives}

 
%----------------------------------------------------------------
\\section{Modeling approach}
%----------------------------------------------------------------


%----------------------------------------------------------------
\\section{Results and discussion}
%----------------------------------------------------------------

'''


for k in tex_dic.keys():
    print(k)
    x = tex_dic[k]
            
    if 'table' in k:
        if len(x)>0:                        
            u ='\n\n'
            for f in x:
                u+=f
                
            tex+=u

    if 'fig' in k:
        if len(x)>0:
                        
            u ='\n\n'
            u +='\\begin{figure}[!htb] \\centering'+'\n'
            for f in x:
                u+='\\includegraphics[width=0.4\\linewidth]{./img/'+f+'}'+'\n'
                os.system('cp  '+f+' '+basetex+baseimg)
    
            u+='\\caption{\\label{fig:'+f.replace('.png','')+'}'+' To be inserted.}'+'\n'
            u+='\\end{figure}'+'\n'*1                        
            tex+=u
            
    
tex+='''

%----------------------------------------------------------------
\\section{Conclusion}
%----------------------------------------------------------------


%----------------------------------------------------------------
\\bibliographystyle{apalike}
\\bibliography{references}
%----------------------------------------------------------------


\\end{document}
'''

tex=tex.replace('toprule','hline').replace('bottomrule','hline').replace('midrule','hline')

with open(basetex+"main.tex", "w") as text_file:
    text_file.write(tex)
    
#%%    
os.system('mkdir -p img; mv *.png img')

#%%