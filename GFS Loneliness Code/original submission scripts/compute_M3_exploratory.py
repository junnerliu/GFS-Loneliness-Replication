#!/usr/bin/env python3
"""New exploratory M3 only, on previously verified GFS M1/M2 analytic sample.
Does not fit or modify M1 or M2. R survey verification is separate and pending.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import patsy
from statsmodels.regression.linear_model import WLS
from scipy.optimize import brentq
from scipy.stats import t
import json,hashlib

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs';OUT.mkdir(exist_ok=True)
SAMPLE=ROOT/'eligible.pkl'
ref_design=pd.read_csv(ROOT/'R_design_check.csv')
COUNTRY={1:'Argentina',2:'Australia',3:'Brazil',4:'Egypt',5:'Germany',6:'India',7:'Indonesia',8:'Israel',9:'Japan',10:'Kenya',11:'Mexico',12:'Nigeria',13:'Philippines',14:'Poland',16:'South Africa',17:'Spain',18:'Tanzania',19:'Turkiye',20:'United Kingdom',22:'United States',23:'Sweden',24:'Hong Kong',25:'China'}
D=pd.read_pickle(SAMPLE).copy()
assert len(D)==125754 and set(D.COUNTRY.astype(int).unique())==set(COUNTRY)
D['help_c']=D.PEOPLE_HELP_Y1-5
D['no_close']=(D.CLOSE_TO_Y1==2).astype(int)
D['interaction']=D.help_c*D.no_close
D['age10']=(D.AGE_Y1-45)/10
D['age10_sq']=D.age10**2
# Original GFS dependent item direction, higher = LESS lonely.
F=('LONELY_Y2 ~ LONELY_Y1 + MENTAL_HEALTH_Y1 + age10 + age10_sq + '
   'CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + interaction + '
   'C(GENDER) + C(EDUCATION_3_Y1) + C(INCOME_FEELINGS_Y1)')

def pm_hk(beta,se):
 beta=np.asarray(beta,float);se=np.asarray(se,float); k=len(beta);v=se**2
 def Q(tau):
  w=1/(v+tau);mu=np.dot(w,beta)/w.sum();return np.dot(w,(beta-mu)**2)
 if Q(0)<=k-1:tau=0.
 else:
  high=.01
  while Q(high)>k-1:
   high*=2
   if high>1e7:raise RuntimeError('bad tau upper')
  tau=brentq(lambda x:Q(x)-(k-1),0,high,xtol=1e-14)
 w=1/(v+tau);m=np.dot(w,beta)/w.sum();qr=np.dot(w,(beta-m)**2)
 sehk=np.sqrt(max(1.,qr/(k-1))/w.sum())
 ci=t.ppf(.975,k-1)*sehk
 wf=1/v;mf=np.dot(wf,beta)/wf.sum();q0=np.dot(wf,(beta-mf)**2)
 i2=100*max(0,(q0-(k-1))/q0) if q0>0 else 0
 pi=t.ppf(.975,k-2)*np.sqrt(tau+sehk**2)
 return dict(k=k,beta_original=m,se_modified_HK=sehk,CI_original_low=m-ci,CI_original_high=m+ci,tau2_PM=tau,I2_pct=i2,PI_original_low=m-pi,PI_original_high=m+pi)

out=[];audit=[];country_counts=[]
for cid in sorted(COUNTRY):
 z=D[D.COUNTRY==cid].copy()
 y,X=patsy.dmatrices(F,z,return_type='dataframe')
 a=X.to_numpy(float);b=y.to_numpy(float).ravel();w=z.ANNUAL_WEIGHT_L2.to_numpy(float)
 sqrt=np.sqrt(w)
 beta=np.linalg.lstsq(a*sqrt[:,None],b*sqrt,rcond=None)[0]
 beta_sm=WLS(b,a,weights=w).fit().params
 diff=float(np.abs(beta-beta_sm).max())
 assert diff<1e-7,(COUNTRY[cid],diff)
 resid=b-a@beta
 bread=np.linalg.inv(a.T@(a*w[:,None]))
 scores=pd.DataFrame((a*(w*resid)[:,None]),columns=X.columns)
 scores['stratum']=z.STRATA.to_numpy();scores['psu']=z.PSU.to_numpy()
 psus=scores.groupby(['stratum','psu'],sort=False).sum()
 meat=np.zeros((a.shape[1],a.shape[1]))
 single=0
 for _, g in psus.groupby(level=0,sort=False):
  u=g.to_numpy();nh=len(u)
  if nh<2:single+=1;continue
  uc=u-u.mean(axis=0,keepdims=True)
  meat+=nh/(nh-1)*(uc.T@uc)
 vcov=bread@meat@bread
 allse=np.sqrt(np.diag(vcov))
 idx=X.columns.get_loc('interaction');bs=float(beta[idx]);se=float(allse[idx]);assert se>0
 ad=ref_design.loc[ref_design.country_code==cid].iloc[0]
 assert len(z)==int(ad['n'])
 assert len(psus)-psus.index.get_level_values(0).nunique()==int(ad['design_df'])
 out.append(dict(country=COUNTRY[cid],country_code=cid,n=len(z),term='help_c:no_close',beta_original=bs,SE_taylor_python=se,beta_severity=-bs,CI_severity_low=-bs-1.96*se,CI_severity_high=-bs+1.96*se))
 audit.append(dict(country=COUNTRY[cid],country_code=cid,n=len(z),columns=a.shape[1],design_df=int(ad.design_df),psu_count=len(psus),single_psu_strata=single,n_without_confidant=int(z.no_close.sum()),weighted_no_confidant_pct=float(100*np.average(z.no_close,weights=w)),help0_to4_without_confidant=int(((z.no_close==1)&(z.PEOPLE_HELP_Y1<=4)).sum()),max_wls_qr_beta_diff=diff,condition_number=float(np.linalg.cond(a.T@(a*w[:,None])))))
 print(f'M3 {COUNTRY[cid]:18s} n={len(z):6d} interaction severity={-bs:+.5f}, surveySE={se:.5f}',flush=True)

Q=pd.DataFrame(out);Q.to_csv(OUT/'M3_Python_Country_Interactions.csv',index=False)
A=pd.DataFrame(audit);A.to_csv(OUT/'M3_Design_Interaction_Diagnostics.csv',index=False)
P=pm_hk(Q.beta_original,Q.SE_taylor_python)
P['term']='help_c:no_close';P['beta_severity']=-P['beta_original'];P['CI_severity_low']=-P['CI_original_high'];P['CI_severity_high']=-P['CI_original_low'];P['PI_severity_low']=-P['PI_original_high'];P['PI_severity_high']=-P['PI_original_low']
pd.DataFrame([P]).to_csv(OUT/'M3_Python_Interaction_Meta.csv',index=False)
SUMMARY={"n":len(D),"populations":D.COUNTRY.nunique(),"interaction_national_coefficients":len(Q),"dependent_variable":"original LONELY_Y2 for regression; coefficients reversed for loneliness severity", "M3_only":True,"M1_reestimated":False,"M2_reestimated":False,"M3_R_independent_replication":"PENDING", "interaction_negative_severity":int((Q.beta_severity<0).sum()),"interaction_positive_severity":int((Q.beta_severity>0).sum()),"weighted_no_confidant_country_min_percent":float(A.weighted_no_confidant_pct.min()),"weighted_no_confidant_country_max_percent":float(A.weighted_no_confidant_pct.max()),"max_QR_vs_WLS_coeff_abs":float(A.max_wls_qr_beta_diff.max()),"meta":P}
(OUT/'M3_verification_status.json').write_text(json.dumps(SUMMARY,ensure_ascii=False,indent=2,default=lambda o:float(o) if isinstance(o,np.floating) else int(o) if isinstance(o,np.integer) else str(o)))
print('META M3',P,flush=True)
