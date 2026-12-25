#!/usr/bin/python
# -*- coding: utf-8 -*-

# pip install --break-system-packages --user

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
from scipy import stats
import pickle

from sklearn.metrics import  r2_score, mean_squared_error, mean_absolute_error

#from util.metrics import rrmse, agreementindex,  lognashsutcliffe,  nashsutcliffe

import skill_metrics as sm
#import scienceplots
from permetrics import RegressionMetric


#%%-----------------------------------------------------------------------------
pd.options.display.float_format = '{:.3f}'.format
palette_color="Set1"#"Blues_r"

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
  
def mean_percentual_error(y_true, y_pred):    
  y_true, y_pred = np.array(y_true).ravel(), np.array(y_pred).ravel()
  return np.mean(np.abs(y_pred - y_true)/np.abs(y_true))*100

def VAF(y_true, y_pred):    
  y_true, y_pred = np.array(y_true).ravel(), np.array(y_pred).ravel()
  return ( 1 - np.var(y_true - y_pred)/np.var(y_true) )*100

def accuracy_log(y_true, y_pred):
    y_true=np.abs(np.array(y_true))
    y_pred=np.abs(np.array(y_pred))
    return (np.abs(np.log10(y_true/y_pred))<0.3).sum()/len(y_true)*100
    

# http://www.jesshamrick.com/2016/04/13/reproducible-plots/
def set_style():
    # This sets reasonable defaults for size for
    # a figure that will go in a paper
    sns.set_context("paper")
    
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
    pl.rc('text', usetex=True)
    #pl.rc('font',**{'family':'sans-serif','sans-serif':['Helvetica']})
    pl.rc('font', family='serif',  serif='Times')

#sns.set(style="ticks", palette="Set1", color_codes=True, font_scale=1.4,)

    
#%%-----------------------------------------------------------------------------
basename='automl_rca_'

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
models_to_remove = []
for m in models_to_remove:
    A = A[A['estimator'] != m]    


datasets_to_remove = []
for m in datasets_to_remove:
    A = A[A['dataset'] != m]    

#%%
metrics=[
         'R2', 'RMSE', 'MAE', 'A20',
        ]
    
metrics_max =  ['NSE', 'VAF', 'R', 'Accuracy','R2','R$^2$', 'KGE', 'WI', 'A20']  

C = []
for k in range(len(A)):
    df=A.iloc[k]
    y_true = np.array(df['y_test'])
    y_pred = np.array(df['y_pred'])
    #X_test = np.array(df['X_test'])
    run = df['run']
    ds_name = df['dataset']
    v=df['target']
    #var_names =['x_'+str(i+1) for i in range(X_test.shape[1])]
    var_names =[df['target']]
    step='TEST'
    #df['EST_PARAMS']['scaler']=df['SCALER']
    
    if len(y_true)>0:
        for v in var_names:
            evaluator = RegressionMetric(y_true, y_pred)
            results = evaluator.get_metrics_by_list_names(
              list_metric_names=metrics, 
            )
            
        
            dic     = {
                'Run':run, 'Output':v, 
                      'Seed':df['seed'], 
                      'Dataset':ds_name, 'Phase':step, 'SI':None,
                      'y_true':y_true.ravel(), 
                      'y_pred':y_pred.ravel(),
                      'Optimizer':None,
                      'Estimator':df['estimator'],
                      }
            for r in results:
                dic[r]=results[r]
                
            dic['R$^2$']=results['R2']
            C.append(dic)

#%%
#fn='./reference/paper_rca_automl_reference.csv'
#Y=pd.read_csv(fn,sep=';')
#print(Y.mean(axis=0))
#%%
       
C = pd.DataFrame(C)
C = C.reindex(sorted(C.columns), axis=1)

C['Dataset'] = [i.split('-UCS')[0] for i in C['Dataset']]

C['Dataset'] = [i.split('-')[0] for i in C['Dataset']]

def replace_var(x):
    x=x.replace('extra_tree','ET').replace('histgb','HGB').replace('lgbm','LGBM')
    x=x.replace('xgb_limitdepth','XGB-LD').replace('xgboost','XGB').replace(' ','-')
        
    return(x)

C['Estimator'] = [replace_var(i) for i in C['Estimator']]

#%%
# # Create the barplot
# pl.figure(figsize=(8, 5))
# C['Estimator'].value_counts().plot(kind='bar')
# pl.title('Estimator Counts')
# pl.xlabel('Estimator')
# pl.ylabel('Count')
# pl.xticks(rotation=45, ha='right')  # Rotate x-axis labels for better readability
# pl.tight_layout()  # Adjust layout to prevent labels from overlapping
# pl.show()

# pl.figure(figsize=(4, 5))  # Adjust figure size as needed
# sns.countplot(x='Estimator', data=C)
# pl.title('Counts of Estimators Used')
# pl.xlabel('Estimator')
# pl.ylabel('Count')
# pl.xticks(rotation=45, ha='right')  # Rotate x-axis labels for better readability
# pl.tight_layout()  # Adjust layout to prevent labels from overlapping
# fn = basename+'estcount'+'.png'
# pl.savefig(fn,  bbox_inches='tight', dpi=300)
# pl.show()

# pl.figure(figsize=(4, 5))
# ax = sns.countplot(x='Estimator', data=C)

# # Add count numbers on top of bars
# for p in ax.patches:
#     ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2., p.get_height()),
#                 ha='center', va='center', xytext=(0, 5), textcoords='offset points')

# pl.xlabel("Estimator")
# pl.ylabel("Count")
# pl.title("Counts of Estimators")
# pl.xticks(rotation=45, ha='right')  # Rotate x-axis labels for better readability
# pl.tight_layout() # Adjust layout to prevent labels from overlapping
# fn = basename+'estcount'+'.png'
# pl.savefig(fn,  bbox_inches='tight', dpi=300)
# pl.show()

#%%


def analyze_groups(data_dict):
    """
    Perform one-way ANOVA and post-hoc analysis on multiple groups
    
    Parameters:
    data_dict (dict): Dictionary with group names as keys and data arrays as values
    """
    # Convert data to format for ANOVA
    groups = []
    group_names = []
    for name, data in data_dict.items():
        groups.append(data)
        group_names.extend([name] * len(data))
    
    # Perform one-way ANOVA
    f_statistic, p_value = stats.f_oneway(*groups)
    
    # Create DataFrame for visualization
    all_data = np.concatenate(groups)
    df = pd.DataFrame({
        'Group': group_names,
        'Value': all_data
    })
    
    # Perform Tukey's HSD test for multiple comparisons
    tukey = stats.tukey_hsd(*groups)
    
    # Create visualization
    pl.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Group', y='Value')
    pl.title('Distribution of Values Across Groups')
    
    # Prepare results
    results = {
        'f_statistic': f_statistic,
        'p_value': p_value,
        'tukey_results': tukey,
        'df': df
    }
    
    return results

# # Example usage (you would replace these with your actual data):
# np.random.seed(42)  # for reproducibility
# group1 = np.random.normal(100, 10, 40)  # mean=100, std=10, size=40
# group2 = np.random.normal(105, 10, 40)  # slightly higher mean
# group3 = np.random.normal(95, 10, 40)   # slightly lower mean
# group4 = np.random.normal(110, 10, 40)  # highest mean

# data = {
#     'Group A': group1,
#     'Group B': group2,
#     'Group C': group3,
#     'Group D': group4
# }

# # Run analysis
# results = analyze_groups(data)

# # Print results
# print(f"One-way ANOVA results:")
# print(f"F-statistic: {results['f_statistic']:.4f}")
# print(f"p-value: {results['p_value']:.4f}")
# print("\nTukey's HSD test results:")
# print(results['tukey_results'])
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
                            
                        results = analyze_groups(dic)
                       
                        anova.append({ #m:fmt(p_),
                                      'Phase':f, 
                                      'Dataset':d,
                                      'Output':o,'Metric':m, 'F-value':fmt(results['f_statistic']), 
                                      'p-value':fmt(results['p_value'],"%1.3g"), })

    if len(groups)>1:
        anova=pd.DataFrame(anova)
        #print(anova)
        fn = basename+'_anova_table_'+f+'.tex'
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        #anova = anova.reindex(sorted(anova.columns), axis=1)
        anova.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt,)
        
        groups=anova.groupby(['Dataset', 'Output'])
        p_value_table=[]
        for g, dg in groups:
            dic = dict(zip(dg['Metric'],dg['p-value']))
            dic[' Dataset'] = g[0]
            dic[' Output'] = g[1]
            p_value_table.append(dic)
        
        p_value_table = pd.DataFrame(p_value_table)    
    
        fn = basename+'_p_values_'+f[0]+'.tex'
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        p_value_table = p_value_table.reindex(sorted(p_value_table.columns), axis=1)
        p_value_table.to_latex(buf=fn, index=False)
        print(p_value_table) 
        #tex_dic['anova_table'].append(fn)
        aux=p_value_table.to_latex(index=False, escape=False, label=fn, caption=cpt,)
        tex_dic['anova_table'].append(aux)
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
                                      'p-value':fmt(p_,"%1.3g"), 'Dataset':d})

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
    
        fn = basename+'_p_values_'+f+'.tex'
        fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        p_value_table = p_value_table.reindex(sorted(p_value_table.columns), axis=1)
        p_value_table.to_latex(buf=fn, index=False)
        print(p_value_table) 
        #tex_dic['anova_table'].append(fn)
        aux=p_value_table.to_latex(index=False, escape=False, label=fn, caption=cpt,)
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
                        
                    d['Output']=o
                    d['$\\mu_{G_1}-\mu_{G_2}$']=result.meandiffs
                    d['Lower']=result.confint[:,0]
                    d['Upper']=result.confint[:,1]
                    d['Reject']=result.reject
                    #print (d.to_latex(index=None))
                    
                    reject_table['Output']=o
                    reject_table['$G_0$']=d['$G_0$']
                    reject_table['$G_1$']=d['$G_1$']
                    reject_table[m]=d['Reject']
                    
            
                #print (reject_table.to_latex(index=None))
                print (reject_table)
                

                fn=basename+'tukey_'+o+'_'+dt+'_'+f+'.tex'
                fn = re.sub(' ','_', re.sub('\/','',fn)).lower()
                fn = re.sub('-','_', re.sub('\/','',fn)).lower()
                reject_table.to_latex(buf=fn, index=False, caption=cpt,)
                print(fn)
                
                aux = reject_table.to_latex(index=False, escape=False, label=fn, caption=cpt,)             
                tex_dic['tukey_table'].append(aux)

#%%
from statsmodels.stats.multicomp import pairwise_tukeyhsd, MultiComparison
import pandas as pd
import re

# Assuming `C` is a predefined DataFrame and `metrics`, `basename`, `cpt`, `tex_dic` are defined elsewhere in your code.

def perform_tukey_analysis(C: pd.DataFrame, metrics: list, basename: str, cpt: str, tex_dic: dict):
    """
    Perform Tukey HSD analysis on grouped data and save results as LaTeX tables.
    
    Args:
        C (pd.DataFrame): Input DataFrame containing experimental data.
        metrics (list): List of metrics to analyze (e.g., ['R2', 'RMSE']).
        basename (str): Base name for output files.
        cpt (str): Caption for LaTeX tables.
        tex_dic (dict): Dictionary to store LaTeX table strings.
    """
    # Group by 'Phase' and 'Dataset'
    for (phase, dataset), group_df in C.groupby(['Phase', 'Dataset']):
        if phase != 'TRAIN':  # Skip training phase
            print(f"\n{'=' * 80}\n{dataset} {phase}\n{'=' * 80}")
            
            # Group by 'Output' within the current phase and dataset
            for output_name, output_group in group_df.groupby(['Output']):
                print(f"Performing Tukey HSD for Output: {output_name}")
                
                # Prepare reject table for storing results
                reject_table = pd.DataFrame()
                
                # Perform Tukey HSD for each metric
                for metric in metrics:
                    data_list = []
                    
                    # Organize data by estimator groups
                    for estimator, estimator_group in output_group.groupby('Estimator'):
                        data_list.extend([{metric: value, 'Estimator': estimator} for value in estimator_group[metric]])
                    
                    # Create DataFrame from collected data
                    metric_df = pd.DataFrame(data_list)
                    
                    # Perform Tukey HSD test
                    mc = MultiComparison(metric_df[metric].values, metric_df['Estimator'].values)
                    tukey_results = mc.tukeyhsd()
                    
                    # Process Tukey results into a DataFrame
                    result_df = pd.DataFrame({
                        '$G_0$': [mc.groupsunique[j] for j in mc.pairindices[0]],
                        '$G_1$': [mc.groupsunique[j] for j in mc.pairindices[1]],
                        'Output': output_name,
                        '$\mu_{G_1}-\mu_{G_2}$': tukey_results.meandiffs,
                        'Lower': tukey_results.confint[:, 0],
                        'Upper': tukey_results.confint[:, 1],
                        'Reject': tukey_results.reject
                    })
                    
                    # Add results to the reject table
                    reject_table['Output'] = result_df['Output']
                    reject_table['$G_0$'] = result_df['$G_0$']
                    reject_table['$G_1$'] = result_df['$G_1$']
                    reject_table[metric] = result_df['Reject']
                
                # Print reject table
                print(reject_table)
                
                # Save reject table as a LaTeX file
                filename = f"{basename}tukey_{output_name}_{dataset}_{phase}.tex"
                filename = re.sub(' ', '_', re.sub('/', '', filename)).lower()
                filename = re.sub('-', '_', re.sub('/', '', filename)).lower()
                
                reject_table.to_latex(buf=filename, index=False, caption=cpt)
                print(f"Saved LaTeX table to: {filename}")
                
                # Append LaTeX table to the dictionary
                tex_dic['tukey_table'].append(
                    reject_table.to_latex(index=False, escape=False, label=filename, caption=cpt)
                )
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
df_table.drop(labels=['Modeling Phase','Dataset',], axis=1, inplace=True)
df_table.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1])
#print(df_table)

os.system('cp '+fn+'.tex'+' ./latex/tables/')

aux = df_table.to_latex( index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1])
tex_dic['comp_table'].append(aux)

sys.exit()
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
    for kind in ['box','bar']:#'box', 'violin']:
        for m in metrics:
            kwargs={'edgecolor':"k", 'capsize':0.05, 'alpha':0.95, 'ci':'sd', 'errwidth':1.0, 'dodge':True, 'aspect':1, 'legend':None, } if kind=='bar' else {'notch':0, 'ci':'sd','aspect':0.85, }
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
def replace_names(s):
    sv = [
            ('inverse_multiquadric', 'Inv. Multiquadric'),
            ('thin_plate_spline', 'T. Plate Spline'),
            ('inv_multiquadric', 'Inv. Multiquadric'),
            ('inverse_quadratic', 'Inv. Quadratic'),
            
            ('linear_cov','linear/cov'),
            ('gamma', '$\gamma$'), ('l2_penalty','$C_2$'),
            ('squared_epsilon_insensitive','$L_2$'),
            ('epsilon_insensitive','$L_1$'),
            ('epsilon','$\\varepsilon$'), ('C', '$C$'),
            ('l1_ratio','$L_1$ ratio'), ('alpha','$\\alpha$'),            
            ('thin_plate','T. Plate'),('cubic','Cubic'),
            ('inverse','Inverse'),('quintic','Quintic'),('linear','Linear'),
            ('penalty','$\gamma$'),('max_degree','$q$'),
            ('hidden_layer_sizes', 'HL'),
            ('learning_rate_init', 'LR'),
            ('rbf_width', '$\gamma$'), 
            ('activation_func', '$G$'),
            ('activation', '$\\varphi$'),
            ('n_hidden', 'HL'),
            ('sigmoid', 'Sigmoid'),
            ('multiquadric', 'Multiquadric'),
            ('hardlim', 'HardLim'),('softlim', 'SoftLim'),
            ('tanh', 'Hyp. Tangent'),
            ('gaussian', 'Gaussian'),
            ('identity', 'Identity'),
            ('swish', 'Swish'),
            ('relu', 'ReLU'),
            ('Kappa', '$\kappa$'),
            ('criterion','Criterion'),
            ('learning_rate','LR'),
            ('friedman_mse','MSE'),
            ('reg_lambda','$\lambda$'),
            ('max_depth','Max. Depth'),
            ('min_samples_leaf','Min. Samples Leaf'),
            ('min_samples_split','Min. Samples Split'),
            ('min_weight_fraction_leaf', 'Min. Weig. Fract. Leaf'),
            ('n_estimators', 'No Estimators'),
            ('presort', 'Presort'),
            ('subsample', 'Subsample'),
            ('n_neighbors','$K$'),
            ('positive','Positive Weights'),
            ('max_terms','Max. Terms'),
            ('max_iter','Max. Iter.'),
            ('min_child_weight','Min. Child Weight'),
            ('colsample_bytree','Col. Sample'),
            ('thin_plate', 'thin-plate'),            
            ('interaction_only','Interaction Only'), 
            ('k1','$k_0$'),
            ('sigma', '$\sigma$'), ('beta', '$\\beta$'),
            ('U/u*','$U/u^*$'), 
            ('B','$B$'),('H','$H$'),('U','$U$'),('u*','$u^*$'),
        ]  
    for s1,s2 in sv:
        r=s.replace(str(s1), s2)
        if(r!=s):
            #print r           
            return r
    return r    
        
#%%
#for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
#    print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))

#%%

def rf_map(s):    
    x=['O']*4
    print(s)
    for i in list(s):
        if i=='linear':
            x[0]='1'
        if i=='linear_cov':
            x[1]='1'
        if i=='quadratic':
            x[2]='1'
        if i=='cubic':
            x[3]='1'
        
    if '1' not in ''.join(x):
        x[1]='1'
        #print(x)

    return ''.join([str(i) for i in x])

parameters=pd.DataFrame()
for (p,d,e,o), df in C.groupby(['Phase','Dataset','Estimator','Output']):
  #if e!= ref_estimator:  
    print (p+'\t'+d+'\t\t'+e+'\t'+str(len(df)))
    aux={}
    par = pd.DataFrame(list(df['Parameters']))
    #par.drop(['scaler'], axis=1, inplace=True)

    if e=='GMDH':
        cols={'ref_functions':'RF', 'admix_features':'MF', 
              'max_layer_count':'ml', 'l2':r"alpha"}
        #par.drop(['ref_functions','n_jobs'], axis=1, inplace=True)
        par.drop(['n_jobs'], axis=1, inplace=True)
        auxp=par['ref_functions'] 
        par['ref_functions'] = [rf_map(i) for i in par['ref_functions'] ]
        par.columns = [ cols[i] for i in par.columns]

        #_t=['activation',]
        #for t in _t:
        #    par[t] = [replace_names(i) for i in par[t].values]


        par_gmdh=par.copy()
        par_gmdh['ref-fun']=auxp
        par_gmdh[metrics]=df[metrics].values
        par_gmdh.to_excel('par_gmdh.xls')
        #par['RF'] = list(par['RF'][0])
        #_t=['RF',]
        #for t in _t:
        #    par[t] = [replace_names(i) for i in par[t].values]
        #print(par)
        #sys.exit()        
            
    if e=='RBFNN':
        #par['hidden_layer_sizes']=[len(j) for j in par['hidden_layer_sizes']]
        _t=['func',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]
            
        print(par); print('\n\n\n\n\n')

    if e=='RBN':
        #par['hidden_layer_sizes']=[len(j) for j in par['hidden_layer_sizes']]
        _t=['kernel',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]
            
        print(par); print('\n\n\n\n\n')
        #sys.exit()

    if e=='ANN':
        par['hidden_layer_sizes']=[len(j) for j in par['hidden_layer_sizes']]
        _t=['activation',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]
    
    if e=='MLP':
        par['NN']=[j[0] for j in par['hidden_layer_sizes']]
        par['hidden_layer_sizes']=[len(j) for j in par['hidden_layer_sizes']]
        _t=['activation',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]
        
        par_=par
    
    if  e=='ELM':
        par.drop(['regressor'], axis=1, inplace=True)
        _t=['activation_func',]
        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]

    if  (e=='SVR' or e=='SVR-L'):
        _t=[]#['loss',]            tex_dic['comp_fig'].append(fn)

        for t in _t:
            par[t] = [replace_names(i) for i in par[t].values]

    if  e=='XGB':
        #par.drop(['objective'], axis=1, inplace=True)
        print(par)

    if  e=='KRR':
        #par.drop(['objective'], axis=1, inplace=True)
        aux=pd.DataFrame([i for i in par['kernel_params']])
        par = pd.concat([par,aux], axis=1)
        par.drop('kernel_params',axis=1,inplace=True)
        print(par)
        #sys.exit()
        

    if  (e=='SVR' or e=='SVR-FS'):
        par['gamma'] = [0 if a=='scale' else a for a in par['gamma']]
        print(par)
        #sys.exit()

    if  (e=='SVM' or e=='SVM-FS' or e=='BRF-SVM'):
        par['gamma'] = [0 if a=='scale' else a for a in par['gamma']]
        print(par)
        #sys.exit()

    if  e=='GPR' or e=='GPR-FS':
        par['$\\nu$'] = [float(str(a).split('nu=')[1].split(')')[0]) for a in par['kernel']]
        par['$l$'] = [float(str(a).split('length_scale=')[1].split(', nu')[0]) for a in par['kernel']]
        par.drop(labels=['kernel'], axis=1, inplace=True)
        print(par)
        #sys.exit()

    par=par.melt()
    par['Estimator']=e
    par['Dataset']=d
    par['Phase']=p
    par['Output']=o
    par['variable'] = [replace_names(i) for i in par['variable'].values]

    parameters = parameters.append(par, sort=True)
        
parameters['Parameter']=parameters['variable']
parameters=parameters[parameters['Parameter']!='regressor'] 


for (p,e,t,d), df in parameters.groupby(['Phase','Estimator', 'Parameter','Dataset']):
 if p=='TEST':
  #if e!= ref_estimator:
   #if '-FS' or 'BRF-' in e:
    print ('='*80+'\n'+t+' - '+e+' - '+str(d)+'\n'+'='*80+'\n')
    pl.figure()
    #--
    #df['Output']= df['Dataset']
    
    if df['value'].unique().shape[0]<=12:
        #df['value']=df['value'].astype(int,errors='ignore',)
        kwargs={"linewidth": 1, 'edgecolor':None,}
        #df['value'] = [str(i) for i in df['value']]
        g = sns.catplot(x='value', col='Output', kind='count', data=df, 
                                                col_wrap=4,
                        order=df['value'].value_counts().index,
                        aspect=0.618, 
                        #palette=palette_color, 
                        palette='Blues_r',
                        **kwargs)
        fmtx='%3d'
        g.set_ylabels('Frequency')#(e+': Parameter '+t)            
        g.fig.tight_layout()
        #if t=='kernel' and e=='RBN':
        #            sys.exit()

        for ax in g.axes.ravel():
            ax.axes.set_xlabel(e+': Parameter '+t)
            ax.set_xticklabels(labels=ax.get_xticklabels(),rotation=90, fontsize=16,)                       
            ax.set_ylim([0, 1.05*ax.get_ylim()[1]])            
            ylabels = ['%3d'% x for x  in ax.get_yticks()]
            ax.set_yticklabels(ylabels,)# fontsize=16,)
            ax.set_xlabel(e+': '+t, )#fontsize=16,)
            ax.set_title('')
            #ax.set_xlabel('Day'); #ax.set_ylabel(m);

        for ax in g.axes.ravel():
            _h=[]
            for pat in ax.patches:
                _h.append(pat.get_height())
             
            _h=np.array(_h)
            _h=_h[~np.isnan(_h)]
            _h_max = np.max(_h)
            for pat in ax.patches:
                _h= 0 if np.isnan(pat.get_height()) else pat.get_height()
                pat.set_height(_h)
                ax.text(
                        x=pat.get_x() + pat.get_width()/2., 
                        #y=1.04*p.get_height(), 
                        y=0.05*_h_max+pat.get_height(), 
                        s=fmtx % pat.get_height(), 
                        #fontsize=16, 
                        color='black', ha='center', 
                        va='bottom', rotation=0, weight='bold',
                       )
        #pl.legend( loc=10, borderaxespad=0., fontsize=16, ) 
        #pl.show()
    else:
        df['value']=df['value'].astype(float,errors='ignore',)    
        kwargs={"linewidth": 1,  'aspect':0.38, 'notch':1}
        #g = sns.catplot(x='value', y='Output', kind='box', data=df,  orient='h', palette=palette_color, **kwargs, )
        #xmin, xmax = g.ax.get_xlim()
        #g.ax.set_xlim(left=0, right=xmax)
        g = sns.catplot(y='value', x='Output', kind='box', data=df, 
                        orient='v', 
                        #palette=palette_color, 
                        palette='Blues_r',
                        **kwargs, )
        #g.ax.set_xlabel(d+' -- '+e+': Parameter '+t, fontsize=16,)
        g.ax.set_xlabel(e+': Parameter '+t, )#fontsize=16,)
        g.ax.set_ylabel(d, rotation=90)
        g.ax.set_ylabel(None)#fontsize=16,)
        g.ax.set_title('')
        g.fig.tight_layout()
        #g.fig.set_figheight(4.00)
        #pl.xticks(rotation=45)
        #g.ax.set_ylabel(e+': Parameter '+t)
        #-pl.figure()
        #-g=sns.distplot(df['value'], kde=False, bins=8, rug=True, norm_hist=False)
        #-g.set_xlabel(e+': Parameter '+t, )#fontsize=16,)
        #-g.set_ylabel(d, rotation=90)
        
#    min, xmax = g.ax.get_xlim()
#    g.ax.set_xlim(left=0, right=xmax)
#    g.fig.tight_layout()
#    g.fig.set_figheight(0.50)
#    pl.xticks(rotation=45)
    fn = basename+'cmppar_'+'__'+d+'__'+e+'__'+t+'_'+p+'.png'
    fn = re.sub('\^','', re.sub('\$','',fn))
    fn = re.sub('\(','', re.sub('\)','',fn))
    fn = re.sub(' ','_', re.sub('\/','',fn))
    fn = re.sub('\\\\','', re.sub('x.','x',fn))
    fn = re.sub('-','_', re.sub('\/','',fn)).lower()
    fn = fn.lower()
    #print(fn)
    pl.savefig(fn, #transparent=True, optimize=True,
               bbox_inches='tight', 
               dpi=300)
    pl.show()
    tex_dic['param_fig'].append(fn)

#sys.exit()    
#%%
#%%         


        # sys.exit()
        # import lime
        # from lime import lime_tabular
        # explainer = lime_tabular.LimeTabularExplainer(
        #     training_data=np.array(X_train),
        #     feature_names=feature_names,
        #     mode='regression'
        # )
        
        # exp = explainer.explain_instance(
        #     data_row=X_test[10], 
        #     predict_fn=reg.predict,
        # )
        
        # exp.show_in_notebook(show_table=True)
        
        #Feature importance (SHAP) 
        # import shap
        # ex = shap.KernelExplainer(reg.predict, X_train)
        # shap.initjs()
        # XX=X_train
        # shap_values = ex.shap_values(XX)
        # pl.figure(figsize=(4,4))
        # shap.summary_plot(shap_values, XX,plot_type="bar",plot_size=(3.5,3.5), show=False) 
        # pl.title(e)
        # pl.tick_params(axis='both',labelsize=14)
        # pl.xlabel('Feature Importance', fontsize=14)
        
        # fn='fi_'+e+'_'+d+'_'+o+'.png'
        # fn = re.sub('\^','', re.sub('\$','',fn))
        # fn = re.sub('\(','', re.sub('\)','',fn))
        # fn = re.sub(' ','_', re.sub('\/','',fn))
        # fn = re.sub('\\\\','', re.sub('x.','x',fn))
        # fn = re.sub('-','_', re.sub('\/','',fn)).lower()
        # fn = fn.lower()
        # print(fn)
        # pl.savefig(fn, transparent=True, optimize=True,
        #            bbox_inches='tight', 
        #            dpi=300)
        # pl.show()
   
# #%%
# unc_tab = pd.DataFrame(unc_tab)


# fn='uncertainty_table_mc'+'.tex'
# unc_tab.to_latex(buf=fn, index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1], float_format="%.1f")
# #print(unc_tab)


# unc_tab_mean=[]
# for (m,c),u1 in unc_tab.groupby(['Model','Case']):
#     print(m,c)
#     w=u1.groupby('Model').agg(fstat)
#     unc_tab_mean.append({'Model':m, 'Case':c, 
#                          'No. features':w['No. features'][0], 
#                          'Median':w['Median'][0], 
#                          'MAD':w['MAD'][0], 
#                          'Uncertainty':w['Uncertainty'][0], 
#                          'RMSE':w['RMSE'][0], 
#                          })
# unc_tab_mean   = pd.DataFrame(unc_tab_mean)

# #aux=unc_tab.to_latex(index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1], float_format="%.1f")
# aux=unc_tab_mean.to_latex(index=False, escape=False, label=fn, caption=cpt, column_format='r'*df_table.shape[1], float_format="%.1f")
# tex_dic['unc_table'].append(aux)

#%%

# # unc_tab=unc_tab[unc_tab['Case']!='Case 1']
# unc_tab.index=[i for i in range(unc_tab.shape[0])]
# unc_tab.sort_values('Case', inplace=True)

# #unc_tab['case']=['FS' if 'FS' in t else 'C'+s.split(' ')[1] for s,t in zip(unc_tab['Case'],unc_tab['Model'])]
# # #unc_tab['case']=['FS' if 'FS' in t else s for s,t in zip(unc_tab['Case'],unc_tab['Model'])]

# pl.figure(figsize=(8,8))
# p1=sns.relplot(x='Uncertainty', y=v_ref, hue='Model', size='No. features', 
#                 style='Model',
#                 col='Case',
#                 sizes=(250, 250),size_norm=(1,len(unc_tab['No. features'].unique())),
#                 data=unc_tab, alpha=0.7,
#                 #palette='Blues_r',
#                 )
# # for line in range(0,unc_tab.shape[0]):
# #       p1.ax.text(x=unc_tab['Uncertainty'][line]+0, y=unc_tab[v_ref][line], 
# #               s=fmt(unc_tab['MAD'][line]),
# #               horizontalalignment='left', size='large', color='black', 
# #               weight='semibold', rotation=0)
     
# fn = basename+'comparison_uncertainty_rmse'+'.png'
# fn = re.sub('\^','', re.sub('\$','',fn))
# fn = re.sub('\(','', re.sub('\)','',fn))
# fn = re.sub(' ','_', re.sub('\/','',fn))
# fn = re.sub('\\\\','', re.sub('x.','x',fn))
# fn = re.sub('-','_', re.sub('\/','',fn)).lower()
# fn = fn.lower()
# #print(fn)
# pl.savefig(fn, transparent=True, optimize=True,
#             bbox_inches='tight', 
#             dpi=300)     
# pl.show()

# tex_dic['unc_fig'].append(fn)


# #sys.exit()    
#%%

#%%
stations = C['Estimator'].unique()
stations.sort()
colors={}
a=['r', 'darkgreen', 'b', 'm', 'c','y', 'olive',  'darkorange', 'brown', 'darkslategray', ]
kol=[a[i]  for i in range(len(stations))]
for i, j in zip(stations,kol): 
    colors[i]=j
    
v_ref = 'RMSE'
v_aux = 'MAE'
k = -1



for (e,d,o,p,), df in C.groupby(['Dataset','Estimator','Output','Phase',]):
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
                      #label='MAE'+' = '+fmt(aux['R$^2$']),
                      )
    #ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(left    = aux['y_true'].min(), right    = 1.1*aux['y_true'].max() )
    ax.set_ylim(bottom  = aux['y_true'].min(), top      = 1.1*aux['y_true'].max() )
    ax.set_title(d+' -- '+e+' ({\\bf '+p+'}) '+'\n'+v_ref+' = '+fmt(df[v_ref][k]))
    ax.set_title(d+' -- '+e+' - '+o+' '+'\n'+v_ref+' = '+fmt(df[v_ref][k])+', '+v_aux+' = '+fmt(df[v_aux][k]))
    ax.set_xlabel('Measured   '+aux['Output'])
    ax.set_ylabel('Predicted  '+aux['Output'])
    ax.set_yticklabels(labels=ax.get_yticks(), rotation=0)
    ax.set_xticklabels(labels=ax.get_xticks(), rotation=0)
    ax.set_aspect(1)
    ax.legend(frameon=False, markerscale=0, loc=0)
    fn = basename+'scatter'+'_bstmdl_'+'__'+e+'__'+o+'__'+d+'__'+p+'.png'
    fn = re.sub('\^','', re.sub('\$','',fn))
    fn = re.sub('\(','', re.sub('\)','',fn)) 
    fn = re.sub(' ','_', re.sub('\/','',fn))
    fn = re.sub('\\\\','', re.sub('x.','x',fn))
    fn = re.sub('-','_', re.sub('\/','',fn)).lower()
    fn = fn.lower()
    #print(fn)
    pl.savefig(fn, transparent=True, bbox_inches='tight', dpi=300)
    
    tex_dic['bstmdlsct_fig'].append(fn)   

    pl.show()
       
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
# to = './'
# fr = '"/home/goliatt/Dropbox/Apps/Overleaf/[ICCSA 2021] Machine Learning Approaches for Estimating Total Organic Carbon/img/"'

# fg=[
#     'zhao_heatmap_correlation.png',
#     'eml__radarchart_train_yudongnan_toc.png',
#     'eml___comparison_datasets_table_yudongnan_train.tex',
#     'eml__comparison_uncertainty_rmse.png',
#     'eml__taylor_diagram__yudongnan__train__toc.png',
#     ]
# f1=glob.glob('eml__comparison_datasets_parameters___*')
# f2=[]
# for i in range(len(f1)):
#     x=f1[i]
#     if 'scaler' not in x:
#         f2.append(x)
        
# fg+= f2

# for f in fg:
#     cmd='cp -v '+f+' '+fr
#     os.system(cmd)
    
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
