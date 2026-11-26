"""Revised analysis for the NHSJS fatigue case study (pre-specified plan).
Prediction time: the morning rating, before that day's training.
Time-valid predictors: previous-night sleep minutes, previous-day training load (rest = 0),
previous-day RHR, previous-day HRV, previous-day fatigue. Same-morning ratings are correlates only.
Rolling-origin evaluation: train on days 1..k, predict day k+1, first window 15 days; sensitivity 10 and 20.
Decision rule: 'predict' language retained only if the primary model beats both baselines on held-out MAE and RMSE."""
import pandas as pd, numpy as np, statsmodels.api as sm, json, warnings
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.ensemble import RandomForestRegressor
from scipy import stats
warnings.filterwarnings('ignore'); R={}
d=pd.read_csv('fatigue_dataset_clean.csv',parse_dates=['Date'])
d['Run']=(d.Type!='Rest').astype(int)
d['Load']=np.where(d.Run==1,d.Duration*d.RPE,0.0)
d['PrevLoad']=d.Load.shift(1); d['PrevRun']=d.Run.shift(1)
d['PrevRHR']=d.RHR.shift(1); d['PrevHRV']=d.HRV.shift(1); d['PrevFat']=d.Fatigue.shift(1)
d['Load3']=d.Load.shift(1).rolling(3).sum(); d['Load7']=d.Load.shift(1).rolling(7).sum()
# descriptives
desc=d[['Fatigue','Soreness','Stress','SleepQ','SleepMin','DeepMin','RHR','HRV','VO2','Load']].describe().T[['count','mean','std','min','max']]
desc.loc['Load_runs']=d.loc[d.Run==1,'Load'].describe()[['count','mean','std','min','max']].values
R['desc']=desc.round(2).to_dict('index')
R['runs']=dict(n=int(d.Run.sum()),easy=int((d.Type=='Easy').sum()),tempo=int((d.Type=='Tempo').sum()),consecutive=int((d.Run*d.Run.shift(1)).sum()))
# session table
s=d[d.Run==1].copy(); s['RestBefore']=[ (s.Date.iloc[i]-s.Date.iloc[i-1]).days-1 if i>0 else None for i in range(len(s))]
s['NextFat']=[d.loc[d.Date==dt+pd.Timedelta(days=1),'Fatigue'].values[0] if (d.Date==dt+pd.Timedelta(days=1)).any() else None for dt in s.Date]
s[['Date','Type','Duration','Miles','AvgHR','RPE','Load','RestBefore','Fatigue','NextFat']].to_csv('table_sessions.csv',index=False)
# day-type comparisons
a=d.loc[d.PrevRun==1,'Fatigue']; b=d.loc[d.PrevRun==0,'Fatigue']
mw=stats.mannwhitneyu(a,b,alternative='two-sided')
R['daytype']=dict(after_run_mean=a.mean(),after_run_sd=a.std(),after_run_n=len(a),other_mean=b.mean(),other_sd=b.std(),other_n=len(b),U=mw.statistic,p=mw.pvalue)
g=d.groupby('Run')[['Fatigue','Soreness','SleepQ','SleepMin']].agg(['mean','std']); R['by_run']=g.round(2).to_string()
wk=d.Wake.str.split(':').apply(lambda x:int(x[0])+int(x[1])/60); R['wake']=wk.groupby(d.Run).mean().round(2).to_dict()
mw2=stats.mannwhitneyu(d.loc[d.Run==1,'SleepMin'],d.loc[d.Run==0,'SleepMin']); R['sleep_by_run_p']=mw2.pvalue
R['run_morning_fatigue']=d.loc[d.Run==1,'Fatigue'].tolist()
# correlations
R['spearman']=d[['Fatigue','Soreness','Stress','SleepQ']].corr('spearman').round(2).to_dict()
sp={}
for v in ['Soreness','Stress','SleepQ']:
    r,p=stats.spearmanr(d.Fatigue,d[v]); sp[v]=(round(r,2),round(p,4))
R['spearman_p']=sp
# modelling set: 35 days (June 13 onward)
m=d.dropna(subset=['PrevLoad','PrevHRV']).reset_index(drop=True); R['n_model']=len(m)
def fit(X,df=m):
    mod=sm.OLS(df.Fatigue,sm.add_constant(df[X])).fit(); return mod
def summ(mod,X,df=m):
    out=dict(n=int(mod.nobs),R2=mod.rsquared,adjR2=mod.rsquared_adj,F=mod.fvalue,Fp=mod.f_pvalue,DW=durbin_watson(mod.resid),
      BG_p=acorr_breusch_godfrey(mod,nlags=1)[1],JB_p=jarque_bera(mod.resid)[1],AIC=mod.aic)
    ci=mod.conf_int(); out['coef']={k:dict(b=mod.params[k],se=mod.bse[k],p=mod.pvalues[k],lo=ci.loc[k,0],hi=ci.loc[k,1]) for k in X}
    Z=df[X]; out['VIF']={k:variance_inflation_factor(sm.add_constant(Z).values,i+1) for i,k in enumerate(X)}
    # standardized coefficients (X and y z-scored)
    zs=sm.OLS((df.Fatigue-df.Fatigue.mean())/df.Fatigue.std(),sm.add_constant((Z-Z.mean())/Z.std())).fit()
    zci=zs.conf_int(); out['std']={k:dict(b=zs.params[k],lo=zci.loc[k,0],hi=zci.loc[k,1]) for k in X}
    inf=mod.get_influence(); cd=inf.cooks_distance[0]; i=int(np.argmax(cd)); j=int(np.argmax(mod.resid.values))
    out['maxcook']=(str(df.Date.iloc[i].date()),cd[i]); out['maxresid']=(str(df.Date.iloc[j].date()),mod.resid.values[j])
    gl=sm.GLSAR(df.Fatigue,sm.add_constant(Z),rho=1).iterative_fit(maxiter=10)
    out['glsar']=dict(rho=float(gl.model.rho[0]),coef={k:dict(b=gl.params[k],p=gl.pvalues[k]) for k in X})
    return out
MODELS={'M1 day-after-run':['PrevRun'],
 'M2 primary objective':['PrevLoad','SleepMin','PrevRHR','PrevHRV'],
 'M3 primary + previous-day fatigue':['PrevLoad','SleepMin','PrevRHR','PrevHRV','PrevFat'],
 'M4 primary + day-after-run':['PrevLoad','SleepMin','PrevRHR','PrevHRV','PrevRun'],
 'M5 primary + morning ratings':['PrevLoad','SleepMin','PrevRHR','PrevHRV','Soreness','Stress','SleepQ']}
R['models']={}; FITS={}
for k,X in MODELS.items():
    mod=fit(X); FITS[k]=mod; R['models'][k]=summ(mod,X)
# sensitivity: primary without July 17
mm=m[m.Date!='2026-07-17']; R['M2_noJul17']=summ(fit(MODELS['M2 primary objective'],mm),MODELS['M2 primary objective'],mm)
# nested test
an=anova_lm(FITS['M2 primary objective'],FITS['M5 primary + morning ratings'])
R['nested']=dict(F=an.F[1],df_num=an.df_diff[1],df_den=an.df_resid[1],p=an['Pr(>F)'][1])
an2=anova_lm(FITS['M2 primary objective'],FITS['M4 primary + day-after-run']); R['nested_run']=dict(F=an2.F[1],p=an2['Pr(>F)'][1])
# rolling loads
for L in ['Load3','Load7']:
    mm=m.dropna(subset=[L]); base=fit(MODELS['M2 primary objective'],mm); ext=fit(MODELS['M2 primary objective']+[L],mm)
    R[L]=dict(n=len(mm),b=ext.params[L],p=ext.pvalues[L],adj_base=base.rsquared_adj,adj_ext=ext.rsquared_adj)
# original published models re-fitted for transparency (in-sample)
o=d.copy(); o['PrevLoadOrig']=d.Load.where(d.Run==1,1.0).shift(1); o.loc[o.Date=='2026-06-17','PrevLoadOrig']=o.loc[o.Date=='2026-06-17','PrevLoadOrig']
# VO2 exploratory (measured days only)
v=d.dropna(subset=['VO2']); r,p=stats.spearmanr(v.VO2,v.Fatigue)
R['vo2']=dict(n=len(v),mean=v.VO2.mean(),sd=v.VO2.std(),min=v.VO2.min(),max=v.VO2.max(),fatigue_values=v.Fatigue.tolist(),rho=r,p=p,
  dates=[str(x.date()) for x in v.Date])
r2,p2=stats.spearmanr(v.VO2,v.Date.map(pd.Timestamp.toordinal)); R['vo2_time']=dict(rho=r2,p=p2)
# rolling-origin evaluation
def rolling(start,seed=42):
    preds={}; ys=[]; dates=[]
    names=['Historical mean','Previous-day fatigue']+list(MODELS)+['Random Forest (M2 predictors)']
    for n in names: preds[n]=[]
    for k in range(start,len(m)):
        tr,te=m.iloc[:k],m.iloc[k]; ys.append(te.Fatigue); dates.append(te.Date)
        preds['Historical mean'].append(tr.Fatigue.mean()); preds['Previous-day fatigue'].append(te.PrevFat)
        for nm,X in MODELS.items():
            mod=sm.OLS(tr.Fatigue,sm.add_constant(tr[X],has_constant='add')).fit()
            preds[nm].append(float(np.r_[1,te[X].values.astype(float)]@mod.params.values))
        rf=RandomForestRegressor(n_estimators=500,min_samples_leaf=2,random_state=seed).fit(tr[MODELS['M2 primary objective']],tr.Fatigue)
        preds['Random Forest (M2 predictors)'].append(float(rf.predict(te[MODELS['M2 primary objective']].to_frame().T)[0]))
    ys=np.array(ys); res={}
    for nm,p in preds.items():
        p=np.array(p); e=ys-p; res[nm]=dict(MAE=np.mean(abs(e)),RMSE=np.sqrt(np.mean(e**2)),R2oos=1-np.sum(e**2)/np.sum((ys-np.mean(ys))**2))
    return res,preds,ys,dates
for st in [10,15,20]:
    res,preds,ys,dates=rolling(st); R[f'roll_{st}']=dict(n_test=len(ys),res=res)
    if st==15: pd.DataFrame({'Date':dates,'Observed':ys,**{k:v for k,v in preds.items()}}).to_csv('rolling_predictions_start15.csv',index=False)
# RF seed sensitivity at 15
R['rf_seeds']=[rolling(15,s)[0]['Random Forest (M2 predictors)']['MAE'] for s in [1,7,99]]
# original-submission RF on chronological split for comparison is not reproduced; documented in text.
json.dump(R,open('results.json','w'),indent=1,default=float)
m.to_csv('model_dataset.csv',index=False)
for k in FITS: FITS[k].save(k.split()[0]+'.pkl')
print('done')
