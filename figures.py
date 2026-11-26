import pandas as pd, numpy as np, statsmodels.api as sm, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
from statsmodels.stats.stattools import durbin_watson
from statsmodels.graphics.tsaplots import plot_acf
plt.rcParams.update({'font.family':'Liberation Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#555','axes.labelcolor':'#222','xtick.color':'#444','ytick.color':'#444','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'savefig.dpi':300})
B,O,A,G='#257de0','#f47230','#00b894','#8a8a8a'
d=pd.read_csv('fatigue_dataset_clean.csv',parse_dates=['Date']); m=pd.read_csv('model_dataset.csv',parse_dates=['Date'])
X2=['PrevLoad','SleepMin','PrevRHR','PrevHRV']; X5=X2+['Soreness','Stress','SleepQ']
lab={'PrevLoad':'Previous-day training load','SleepMin':'Sleep duration (previous night)','PrevRHR':'Previous-day resting HR','PrevHRV':'Previous-day HRV','Soreness':'Soreness rating','Stress':'Stress rating','SleepQ':'Sleep-quality rating'}
fit=lambda X:sm.OLS(m.Fatigue,sm.add_constant(m[X])).fit(); M2,M5=fit(X2),fit(X5)
fmt=mdates.DateFormatter('%b %d')
# Figure 1
fig,ax=plt.subplots(figsize=(7.5,3.2))
ax.plot(d.Date,d.Fatigue,color=B,lw=2,marker='o',ms=5,zorder=3,label='Morning fatigue')
run=d[d.Type!='Rest']
ax.scatter(run.Date,[0.55]*len(run),marker='^',s=40,color=O,zorder=3,label='Run day (easy or tempo)',clip_on=False)
for dt,txt in [('2026-06-21','Jun 21: 4'),('2026-07-17','Jul 17: 5')]:
    y=d.loc[d.Date==dt,'Fatigue'].values[0]; ax.annotate(txt,(pd.Timestamp(dt),y),xytext=(-28,6),textcoords='offset points',fontsize=9,color='#222')
ax.set_ylim(0.4,7); ax.set_yticks(range(1,8)); ax.set_ylabel('Fatigue (1 = very low, 7 = very high)')
ax.xaxis.set_major_locator(mdates.DayLocator(interval=4)); ax.xaxis.set_major_formatter(fmt); ax.set_xlim(pd.Timestamp('2026-06-11'),pd.Timestamp('2026-07-18'))
ax.legend(frameon=False,loc='upper left',ncol=2); fig.tight_layout(); fig.savefig('Figure1.png'); plt.close()
# Figure 2 held-out
r=pd.read_csv('rolling_predictions_start15.csv',parse_dates=['Date'])
fig,(a1,a2)=plt.subplots(2,1,figsize=(7.5,5.2),sharex=True,gridspec_kw={'height_ratios':[3,2]})
a1.plot(r.Date,r.Observed,color='#222',marker='o',ms=5,lw=0,label='Observed fatigue',zorder=4)
a1.plot(r.Date,r['M2 primary objective'],color=B,lw=2,marker='s',ms=4,label='Primary linear model')
a1.plot(r.Date,r['Random Forest (M2 predictors)'],color=O,lw=2,ls='--',marker='D',ms=4,label='Random Forest')
a1.plot(r.Date,r['Historical mean'],color=G,lw=1.5,ls=':',label='Historical-mean baseline')
a1.set_ylabel('Fatigue'); a1.set_ylim(0,5.6); a1.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
e2=r.Observed-r['M2 primary objective']; eR=r.Observed-r['Random Forest (M2 predictors)']
w=0.38; xs=mdates.date2num(r.Date)
a2.bar(xs-w/2,e2,width=w,color=B,label='Primary linear model'); a2.bar(xs+w/2,eR,width=w,color=O,hatch='///',edgecolor='white',label='Random Forest')
a2.set_ylim(-1.4,3.2); a2.axhline(0,color='#555',lw=0.8); a2.set_ylabel('Error (observed − predicted)'); a2.legend(frameon=False,fontsize=9,loc='upper left')
a2.xaxis.set_major_formatter(fmt); a2.xaxis.set_major_locator(mdates.DayLocator(interval=3))
fig.tight_layout(); fig.savefig('Figure2.png'); plt.close()
# Figure 3 standardized coefficients with 95% CI
def stdfit(X):
    Z=m[X]; return sm.OLS((m.Fatigue-m.Fatigue.mean())/m.Fatigue.std(),sm.add_constant((Z-Z.mean())/Z.std())).fit()
fig,axs=plt.subplots(1,2,figsize=(7.5,3.6),sharex=True)
for ax,X,ttl,c,mk in [(axs[0],X2,'Primary model (time-valid predictors)',B,'o'),(axs[1],X5,'Primary model + morning ratings',A,'s')]:
    s=stdfit(X); ci=s.conf_int(); y=np.arange(len(X))[::-1]
    ax.errorbar(s.params[X],y,xerr=[s.params[X]-ci.loc[X,0],ci.loc[X,1]-s.params[X]],fmt=mk,color=c,ms=6,capsize=3,lw=1.5)
    ax.axvline(0,color='#555',lw=0.8); ax.set_yticks(y); ax.set_yticklabels([lab[k] for k in X],fontsize=9); ax.set_title(ttl,fontsize=10)
    ax.set_xlabel('Standardized coefficient (95% CI)')
fig.tight_layout(); fig.savefig('Figure3.png'); plt.close()
# Figure 4 residual vs fitted (separate panels)
fig,axs=plt.subplots(1,2,figsize=(7.5,3.3),sharey=True)
for ax,mod,ttl,c,mk in [(axs[0],M2,'Primary model',B,'o'),(axs[1],M5,'Primary model + morning ratings',A,'s')]:
    ax.scatter(mod.fittedvalues,mod.resid,color=c,marker=mk,s=28,edgecolor='white',lw=0.8); ax.axhline(0,color='#555',lw=0.8)
    j=int(np.argmax(mod.resid.values)); ax.annotate(m.Date.iloc[j].strftime('%b %d'),(mod.fittedvalues.iloc[j],mod.resid.iloc[j]),xytext=(6,-4),textcoords='offset points',fontsize=9)
    ax.set_title(ttl,fontsize=10); ax.set_xlabel('Fitted fatigue')
axs[0].set_ylabel('Residual'); fig.tight_layout(); fig.savefig('Figure4.png'); plt.close()
# Figure 5 Q-Q
fig,axs=plt.subplots(1,2,figsize=(7.5,3.3),sharey=True)
for ax,mod,ttl,c,mk in [(axs[0],M2,'Primary model',B,'o'),(axs[1],M5,'Primary model + morning ratings',A,'s')]:
    z=mod.get_influence().resid_studentized_internal; z=np.sort(z); q=np.sort(np.random.default_rng(0).normal(size=1)) 
    from scipy import stats; th=stats.norm.ppf((np.arange(1,len(z)+1)-0.5)/len(z))
    ax.scatter(th,z,color=c,marker=mk,s=26,edgecolor='white',lw=0.8); lim=[-2.6,3.6]; ax.plot(lim,lim,color='#555',lw=0.8)
    ax.set_title(ttl,fontsize=10); ax.set_xlabel('Theoretical normal quantile')
axs[0].set_ylabel('Standardized residual'); fig.tight_layout(); fig.savefig('Figure5.png'); plt.close()
# Figure 6 residuals over time + ACF
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.5,3.2),gridspec_kw={'width_ratios':[3,2]})
a1.plot(m.Date,M2.resid,color=B,marker='o',ms=4,lw=1.5); a1.axhline(0,color='#555',lw=0.8)
a1.set_ylabel('Residual (primary model)'); a1.xaxis.set_major_formatter(fmt); a1.xaxis.set_major_locator(mdates.DayLocator(interval=7))
a1.set_title('Residuals by date (Durbin–Watson = %.2f)'%durbin_watson(M2.resid),fontsize=10)
plot_acf(M2.resid,lags=7,ax=a2,color=B,vlines_kwargs={'colors':B},title=None,zero=False); a2.set_title('Residual autocorrelation',fontsize=10); a2.set_xlabel('Lag (days)'); a2.set_ylim(-0.6,0.8)
fig.tight_layout(); fig.savefig('Figure6.png'); plt.close()
print('ok')
