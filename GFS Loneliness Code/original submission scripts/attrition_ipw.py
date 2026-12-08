#!/usr/bin/env python3
"""GFS W1 baseline-complete retention-IPW sensitivity (exploratory, not GFS official high-dim IPW).
Baseline GFS Year2 rectangular weight R2 multiplies stabilized inverse probability of eligibility for loneliness W2.
Country-specific weighted binomial GLM uses only eligible baseline features (main extended model predictors), with p clipping to [0.05,0.95]; reports diagnostics and Taylor standard errors.
"""
import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'] : os.environ[v]='1'
import numpy as np, pandas as pd, statsmodels.api as sm, warnings, time, json, hashlib
from scipy.stats import t
from scipy.optimize import brentq
from pathlib import Path
from sklearn.metrics import roc_auc_score
START=time.time()
O=Path('/mnt/data/gfs_phase4_archive_work/new_sensitivity');O.mkdir(parents=True,exist_ok=True)
SRC=Path('/mnt/data/gfs_all_countries_wave2.csv')
cols=['COUNTRY','WAVE_Y2','ANNUAL_WEIGHT_R2','ANNUAL_WEIGHT_L2','STRATA','PSU','PEOPLE_HELP_Y1','CLOSE_TO_Y1','LONELY_Y1','LONELY_Y2','MENTAL_HEALTH_Y1','AGE_Y1','GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1','CONTENT_Y1','SAT_RELATNSHP_Y1']
d=pd.read_csv(SRC,usecols=cols,low_memory=False)
for c in cols:
 if c not in ('STRATA','PSU'):d[c]=pd.to_numeric(d[c],errors='coerce')
base=(d.PEOPLE_HELP_Y1.between(0,10)&d.CLOSE_TO_Y1.isin([1,2])&d.LONELY_Y1.between(0,10)&d.MENTAL_HEALTH_Y1.between(0,10)&d.AGE_Y1.between(18,99)&d.GENDER.isin([1,2,3])&d.EDUCATION_3_Y1.isin([1,2,3])&d.INCOME_FEELINGS_Y1.isin([1,2,3,4])&d.CONTENT_Y1.between(0,10)&d.SAT_RELATNSHP_Y1.between(0,10)&d.ANNUAL_WEIGHT_R2.gt(0)&d.STRATA.notna()&d.PSU.notna())
d=d.loc[base].copy()
d['observed']=(d.WAVE_Y2.eq(2)&d.LONELY_Y2.between(0,10)&d.ANNUAL_WEIGHT_L2.gt(0))
d['help_c']=d.PEOPLE_HELP_Y1-5
d['no_close']=(d.CLOSE_TO_Y1==2).astype(float)
d['age10']=(d.AGE_Y1-45)/10;d['age10_sq']=d.age10**2
feat=['LONELY_Y1','MENTAL_HEALTH_Y1','age10','age10_sq','CONTENT_Y1','SAT_RELATNSHP_Y1','help_c','no_close']
name={1:'Argentina',2:'Australia',3:'Brazil',4:'Egypt',5:'Germany',6:'India',7:'Indonesia',8:'Israel',9:'Japan',10:'Kenya',11:'Mexico',12:'Nigeria',13:'Philippines',14:'Poland',16:'South Africa',17:'Spain',18:'Tanzania',19:'Turkiye',20:'United Kingdom',22:'United States',23:'Sweden',24:'Hong Kong',25:'China'}

def Xmat(g):
 X=g[feat].reset_index(drop=True).copy()
 for v in ('GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1'):
  X=pd.concat([X,pd.get_dummies(g[v].astype(int).astype(str),prefix=v,drop_first=True,dtype=float).reset_index(drop=True)],axis=1)
 X.insert(0,'Intercept',1.0)
 X=X.loc[:,X.nunique(dropna=False)>1]
 if 'Intercept' not in X: X.insert(0,'Intercept',1.0)
 return X.to_numpy(float),list(X.columns)

def wls_beta_se(g,y,w,x):
 a=np.linalg.pinv((x.T*w)@x,hermitian=True)
 b=a@((x.T*w)@y)
 res=y-x@b
 codes,uu=pd.factorize(pd.MultiIndex.from_arrays([g.STRATA,g.PSU]),sort=False)
 strata=np.array(uu.get_level_values(0));sc=np.zeros((len(uu),x.shape[1]),float)
 np.add.at(sc,codes,x*(w*res)[:,None]); meat=np.zeros((x.shape[1],x.shape[1]),float)
 for h in np.unique(strata):
  z=sc[strata==h];n=len(z)
  if n<2:continue
  z=z-z.mean(axis=0);meat+=n/(n-1)*(z.T@z)
 se=np.sqrt(np.maximum(0,np.diag(a@meat@a)))
 return b,se

def PMHK(g):
 b=np.asarray(g.beta,float);v=np.asarray(g.se,float)**2;k=len(b)
 def Q(tau):
  w=1/(v+tau);mu=np.dot(w,b)/sum(w);return float(sum(w*(b-mu)**2))
 tau=0 if Q(0)<=k-1 else brentq(lambda u: Q(u)-(k-1),0,1e8,xtol=1e-14)
 w=1/(v+tau);mu=np.dot(w,b)/sum(w);q=Q(tau);se=np.sqrt(max(1,q/(k-1))/sum(w));ci=mu+t.ppf([.025,.975],k-1)*se
 wf=1/v;mf=np.dot(wf,b)/sum(wf);q0=sum(wf*(b-mf)**2);i2=100*max(0,(q0-(k-1))/q0)
 return {'k':k,'beta_original':float(mu),'SE_modified_HK':float(se),'CI_original_low':float(ci[0]),'CI_original_high':float(ci[1]),'tau2':float(tau),'I2_pct':float(i2),'beta_severity':float(-mu),'CI_severity_low':float(-ci[1]),'CI_severity_high':float(-ci[0])}

results=[];diag=[]
for ci,(country,g) in enumerate(d.groupby('COUNTRY',sort=True),1):
 g=g.reset_index(drop=True);X,cn=Xmat(g);ret=g.observed.to_numpy(bool)
 # Equal-mean scaling prevents huge survey weights from inflating IRLS numerics
 wb=g.ANNUAL_WEIGHT_R2.to_numpy(float);wbscaled=wb/np.mean(wb)
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always')
  mod=sm.GLM(ret.astype(float),X,family=sm.families.Binomial(),freq_weights=wbscaled)
  fit=mod.fit(maxiter=150,tol=1e-9)
 p=np.asarray(fit.predict(X)); pcl=np.clip(p,.05,.95)
 pbar=float(np.average(ret,weights=wb));wret=wb[ret]*(pbar/pcl[ret]);wret_raw=wb[ret]/pcl[ret]
 # additional trimmed estimate at 1st/99th retained-weight percentiles
 trlo,trhi=np.percentile(wret,[1,99]);wt=np.clip(wret,trlo,trhi)
 xx=X[ret];yy=g.loc[ret,'LONELY_Y2'].to_numpy(float);gr=g.loc[ret].copy()
 for method,weights in (('ipw_stabilized_clipped',wret),('ipw_stabilized_plus_winsor1_99',wt),('official_L2_crosscheck',g.loc[ret,'ANNUAL_WEIGHT_L2'].to_numpy(float))):
  b,se=wls_beta_se(gr,yy,weights,xx)
  for v in ('help_c','no_close'):
   j=cn.index(v)
   results.append(dict(method=method,country=name[country],country_code=int(country),term=v,n=int(sum(ret)),beta=float(b[j]),se=float(se[j]),beta_severity=float(-b[j])))
 neff=(np.sum(wret)**2)/np.sum(wret**2);neff0=(np.sum(wb[ret])**2)/np.sum(wb[ret]**2)
 diag.append(dict(country=name[country],country_code=int(country),n_baseline=len(g),n_retained=int(sum(ret)),pct_missing=100*(1-np.mean(ret)),weighted_retention=pbar,prop_min=float(p.min()),prop_p01=float(np.percentile(p,1)),prop_p05=float(np.percentile(p,5)),prop_p50=float(np.percentile(p,50)),prop_p95=float(np.percentile(p,95)),prop_max=float(p.max()),p_low_lt05=int((p<.05).sum()),p_high_gt95=int((p>.95).sum()),ipw_factor_max=float(np.max(pbar/pcl[ret])),ipw_factor_p99=float(np.percentile(pbar/pcl[ret],99)),ipw_max=float(wret.max()),ipw_p99=float(np.percentile(wret,99)),effective_n=float(neff),effective_n_baseline_weight=float(neff0),weighted_auc=float(roc_auc_score(ret,p,sample_weight=wb)) if 0<ret.mean()<1 else float('nan'),glm_converged=bool(fit.converged),glm_warning=';'.join(sorted(set(str(x.message) for x in caught)))[:500]))
 print(f'{ci:02d}/23 {name[country]:<18} baseline {len(g):6d} observed {sum(ret):6d} p<.05 {(p<.05).sum():4d} max weight factor {max(pbar/pcl[ret]):6.2f} elapsed {time.time()-START:.1f}s',flush=True)

a=pd.DataFrame(results);a.to_csv(O/'ipw_country_results.csv',index=False)
s=pd.DataFrame(diag);s.to_csv(O/'ipw_diagnostics.csv',index=False)
meta=[]
for (m,v), gg in a.groupby(['method','term']):meta.append({'method':m,'term':v,**PMHK(gg)})
meta=pd.DataFrame(meta);meta.to_csv(O/'ipw_meta.csv',index=False)
report={'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'baseline_n':len(d),'retained_n':int(d.observed.sum()),'populations':int(d.COUNTRY.nunique()),'propensity_model':'country-specific R2-weighted GLM Binomial on all main-model baseline covariates; all covariates complete by baseline filter','propensity_bounds':[0.05,0.95],'outcome_design':'R2 * within-country weighted retention probability / propensity on observed baseline panel; design Taylor SE; PM+modifiedHK meta','important_warning':'This is exploratory attrition sensitivity, NOT a replica of the extensive GFS official attrition weighting, and does not address MNAR. Propensity model uncertainty not propagated into Taylor SE.','elapsed_sec':time.time()-START}
(O/'ipw_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print('META\n',meta.to_string(index=False))
print('DIAGNOSTICS summary:',s[['pct_missing','weighted_retention','ipw_factor_max','effective_n','weighted_auc']].describe().to_string())
print('REPORT',json.dumps(report,indent=2))
