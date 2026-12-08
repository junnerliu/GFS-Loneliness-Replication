import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import t
from scipy.optimize import brentq
O=Path('/mnt/data/gfs_phase4_archive_work/new_sensitivity')
cols=['COUNTRY','WAVE_Y2','ANNUAL_WEIGHT_R2','ANNUAL_WEIGHT_L2','STRATA','PSU','PEOPLE_HELP_Y1','CLOSE_TO_Y1','LONELY_Y1','LONELY_Y2','MENTAL_HEALTH_Y1','AGE_Y1','GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1','CONTENT_Y1','SAT_RELATNSHP_Y1','DOI_ANNUAL_Y1','DOI_ANNUAL_Y2']
d=pd.read_csv('/mnt/data/gfs_all_countries_wave2.csv',usecols=cols,low_memory=False)
for c in cols:
 if c not in ['STRATA','PSU','DOI_ANNUAL_Y1','DOI_ANNUAL_Y2']:d[c]=pd.to_numeric(d[c],errors='coerce')
m=(d.PEOPLE_HELP_Y1.between(0,10)&d.CLOSE_TO_Y1.isin([1,2])&d.LONELY_Y1.between(0,10)&d.MENTAL_HEALTH_Y1.between(0,10)&d.AGE_Y1.between(18,99)&d.GENDER.isin([1,2,3])&d.EDUCATION_3_Y1.isin([1,2,3])&d.INCOME_FEELINGS_Y1.isin([1,2,3,4])&d.CONTENT_Y1.between(0,10)&d.SAT_RELATNSHP_Y1.between(0,10)&d.ANNUAL_WEIGHT_R2.gt(0)&d.STRATA.notna()&d.PSU.notna()&d.WAVE_Y2.eq(2)&d.LONELY_Y2.between(0,10)&d.ANNUAL_WEIGHT_L2.gt(0))
d=d.loc[m].copy();d['help_c']=d.PEOPLE_HELP_Y1-5;d['no_close']=(d.CLOSE_TO_Y1==2).astype(float);d['age10']=(d.AGE_Y1-45)/10;d['age10_sq']=d.age10**2
a=pd.to_datetime(d.DOI_ANNUAL_Y1,format='%m/%d/%Y',errors='coerce');b=pd.to_datetime(d.DOI_ANNUAL_Y2,format='%m/%d/%Y',errors='coerce');d['lag']=(b-a).dt.days
print('n',len(d),'bad dates',d.lag.isna().sum(),'lag quantile',d.lag.quantile([0,.01,.05,.5,.95,.99,1]).to_dict())
feat=['LONELY_Y1','MENTAL_HEALTH_Y1','age10','age10_sq','CONTENT_Y1','SAT_RELATNSHP_Y1','help_c','no_close']
name={1:'Argentina',2:'Australia',3:'Brazil',4:'Egypt',5:'Germany',6:'India',7:'Indonesia',8:'Israel',9:'Japan',10:'Kenya',11:'Mexico',12:'Nigeria',13:'Philippines',14:'Poland',16:'South Africa',17:'Spain',18:'Tanzania',19:'Turkiye',20:'United Kingdom',22:'United States',23:'Sweden',24:'Hong Kong',25:'China'}

def fit(g,lag=False):
 gg=g.dropna(subset=['lag']).copy() if lag else g
 xx=gg[feat].reset_index(drop=True).copy()
 for k in ('GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1'):
  xx=pd.concat([xx,pd.get_dummies(gg[k].astype(int).astype(str),prefix=k,drop_first=True,dtype=float).reset_index(drop=True)],axis=1)
 if lag:
  xx['lag_years']=(gg.lag.to_numpy()-gg.lag.mean())/365.25
 xx.insert(0,'Intercept',1.0)
 xx=xx.loc[:,xx.nunique(dropna=False)>1]
 if 'Intercept' not in xx:xx.insert(0,'Intercept',1.0)
 X=xx.to_numpy(float);y=gg.LONELY_Y2.to_numpy(float);w=gg.ANNUAL_WEIGHT_L2.to_numpy(float)
 A=np.linalg.pinv((X.T*w)@X,hermitian=True);bb=A@((X.T*w)@y);sc=np.zeros((len(gg),len(bb)),float)
 code,u=pd.factorize(pd.MultiIndex.from_arrays([gg.STRATA,gg.PSU]));agg=np.zeros((len(u),len(bb)),float)
 np.add.at(agg,code,X*(w*(y-X@bb))[:,None]);group=np.asarray(u.get_level_values(0));meat=np.zeros((len(bb),len(bb)),float)
 for i in np.unique(group):
  z=agg[group==i];nn=len(z)
  if nn<2:continue
  z=z-z.mean(axis=0);meat+=nn/(nn-1)*(z.T@z)
 S=np.sqrt(np.maximum(np.diag(A@meat@A),0))
 return {term:(bb[xx.columns.get_loc(term)],S[xx.columns.get_loc(term)]) for term in ['help_c','no_close']},len(gg)

def re(g):
 ef=g.beta.to_numpy();se=g.se.to_numpy();k=len(ef);v=se**2
 def Q(tau):
  w=1/(v+tau);m=np.dot(w,ef)/sum(w);return sum(w*(ef-m)**2)
 tau=0 if Q(0)<=k-1 else brentq(lambda z:Q(z)-(k-1),0,1e8,xtol=1e-14)
 w=1/(v+tau);m=np.dot(w,ef)/sum(w);sd=np.sqrt(max(1,Q(tau)/(k-1))/sum(w));CI=m+t.ppf([.025,.975],k-1)*sd
 return dict(k=k,beta_severity=-m,CI_severity_low=-CI[1],CI_severity_high=-CI[0],tau2=tau)
rows=[];logs=[]
for cid,g in d.groupby('COUNTRY',sort=True):
 for method in ('baseline','adjust_lag'):
  estimates,n=fit(g,lag=(method=='adjust_lag'))
  for term,(b,se) in estimates.items():rows.append(dict(country=name[cid],method=method,term=term,beta=b,se=se,n=n))
 logs.append(dict(country=name[cid],n=len(g),n_lag_available=g.lag.notna().sum(),lag_mean=g.lag.mean(),lag_min=g.lag.min(),lag_max=g.lag.max(),lag_sd=g.lag.std()))
a=pd.DataFrame(rows);logs=pd.DataFrame(logs)
a.to_csv(O/'interview_lag_country.csv',index=False);logs.to_csv(O/'interview_lag_diagnostics.csv',index=False)
meta=[]
for (meth,term),g in a.groupby(['method','term']):meta.append(dict(method=meth,term=term,**re(g)))
meta=pd.DataFrame(meta);meta.to_csv(O/'interview_lag_meta.csv',index=False)
print(meta.to_string(index=False))
print(logs[['country','n','n_lag_available','lag_mean','lag_sd']].to_string(index=False))
