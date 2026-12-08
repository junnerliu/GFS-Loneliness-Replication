#!/usr/bin/env python3
"""GFS MNAR stress test based on prior targeted three-W2-variable chained PMM. NOT official GFS MICE.
20 independent imputations, 5 chained sweeps each, within-country 5-donor PMM.
L2-weighted donor regressions, R2-weighted all-baseline regressions, design Taylor SE,
Rubin across imputations within country and Paule-Mandel modified HK across countries.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,hashlib,json,time
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.stats import t
from statsmodels.stats.meta_analysis import combine_effects
BASE=Path(__file__).resolve().parent
O=Path(os.environ.get('GFS_OUTPUT_DIR', str(BASE/'results')));O.mkdir(parents=True,exist_ok=True)
SRC=os.environ.get('GFS_SOURCE_CSV',str(BASE/'gfs_all_countries_wave2.csv'));START=time.time();M=20;SWEEPS=5
names={1:'Argentina',2:'Australia',3:'Brazil',4:'Egypt',5:'Germany',6:'India',7:'Indonesia',8:'Israel',9:'Japan',10:'Kenya',11:'Mexico',12:'Nigeria',13:'Philippines',14:'Poland',16:'South Africa',17:'Spain',18:'Tanzania',19:'Turkiye',20:'United Kingdom',22:'United States',23:'Sweden',24:'Hong Kong',25:'China'}
ycols=['LONELY_Y2','MENTAL_HEALTH_Y2','SAT_RELATNSHP_Y2']
cols=['COUNTRY','WAVE_Y2','ANNUAL_WEIGHT_R2','ANNUAL_WEIGHT_L2','STRATA','PSU','PEOPLE_HELP_Y1','CLOSE_TO_Y1','LONELY_Y1','MENTAL_HEALTH_Y1','AGE_Y1','GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1','CONTENT_Y1','SAT_RELATNSHP_Y1']+ycols
d=pd.read_csv(SRC,usecols=cols,low_memory=False)
for c in cols:
 if c not in ('PSU','STRATA'):d[c]=pd.to_numeric(d[c],errors='coerce')
b=(d.PEOPLE_HELP_Y1.between(0,10)&d.CLOSE_TO_Y1.isin((1,2))&d.LONELY_Y1.between(0,10)&d.MENTAL_HEALTH_Y1.between(0,10)&d.AGE_Y1.between(18,99)&d.GENDER.isin((1,2,3))&d.EDUCATION_3_Y1.isin((1,2,3))&d.INCOME_FEELINGS_Y1.isin((1,2,3,4))&d.CONTENT_Y1.between(0,10)&d.SAT_RELATNSHP_Y1.between(0,10)&d.ANNUAL_WEIGHT_R2.gt(0))
d=d.loc[b].copy();d['help_c']=d.PEOPLE_HELP_Y1-5;d['no_close']=(d.CLOSE_TO_Y1==2).astype(float);d['age10']=(d.AGE_Y1-45)/10;d['age10_sq']=d.age10**2
features=['LONELY_Y1','MENTAL_HEALTH_Y1','age10','age10_sq','CONTENT_Y1','SAT_RELATNSHP_Y1','help_c','no_close']

def matrix(g):
 x=g[features].reset_index(drop=True).copy()
 for k in ('GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1'):
  x=pd.concat([x,pd.get_dummies(g[k].astype(int).astype(str),prefix=k,drop_first=True,dtype=float).reset_index(drop=True)],axis=1)
 x.insert(0,'Intercept',1.)
 x=x.loc[:,x.nunique(dropna=False)>1]
 if 'Intercept' not in x:x.insert(0,'Intercept',1.)
 return x.to_numpy(float),x.columns.tolist()

def pmm(xo,xm,yo,wo,rng):
 if not len(xm):return np.empty(0,float)
 w=wo/wo.mean();xtw=xo.T*w;iv=np.linalg.pinv(xtw@xo,hermitian=True)
 beta=iv@(xtw@yo);res=yo-xo@beta
 v=iv*float(np.dot(w,res**2)/max(1,len(yo)-xo.shape[1]));ev,U=np.linalg.eigh((v+v.T)/2)
 draw=beta+U@(np.sqrt(np.maximum(ev,0.))*rng.normal(size=len(ev)))
 k=min(5,len(yo));_,ix=cKDTree((xo@beta)[:,None]).query((xm@draw)[:,None],k=k)
 if k==1:return yo[ix]
 return yo[ix[np.arange(len(ix)),rng.integers(0,k,size=len(ix))]]

def taylor(X,y,w,codes,npsu,groupidx):
 A=np.linalg.pinv((X.T*w)@X,hermitian=True);beta=A@((X.T*w)@y)
 scores=np.zeros((npsu,X.shape[1]),float)
 np.add.at(scores,codes,X*(w*(y-X@beta))[:,None])
 meat=np.zeros((X.shape[1],X.shape[1]))
 for ix in groupidx:
  nn=len(ix)
  if nn<2:continue
  z=scores[ix];z=z-z.mean(axis=0);meat+=nn/(nn-1)*(z.T@z)
 return beta,np.maximum(np.diag(A@meat@A),0.)

def meta(df,term):
 rr=combine_effects(df.estimate.to_numpy(),df.se_rubin.to_numpy()**2,method_re='iterated')
 tau2=max(0,float(rr.tau2));w=1/(df.se_rubin.to_numpy()**2+tau2)
 mu=float(np.dot(w,df.estimate)/w.sum());k=len(w);q=float(np.dot(w,(df.estimate.to_numpy()-mu)**2))
 se=float(np.sqrt(max(1,q/(k-1))/w.sum()));ci=mu+t.ppf([.025,.975],k-1)*se
 return {'term':term,'k':k,'beta_original':mu,'SE_modified_HK':se,'CI_original_low':ci[0],'CI_original_high':ci[1],'p':float(2*t.sf(abs(mu/se),k-1)),'tau2':tau2,'I2_pct':max(0,(rr.q-(k-1))/max(1e-12,rr.q))*100,'PI_original_low':mu-t.ppf(.975,k-2)*np.sqrt(tau2+se**2),'PI_original_high':mu+t.ppf(.975,k-2)*np.sqrt(tau2+se**2)}

out=[];delta=[];traces=[];missing=[]
for ic,(c,g) in enumerate(d.groupby('COUNTRY',sort=True),1):
 g=g.reset_index(drop=True);X,colsX=matrix(g);n=len(g)
 orig=g[ycols].to_numpy(float);q=(np.isfinite(orig)&(orig>=0)&(orig<=10)&g.WAVE_Y2.eq(2).to_numpy()[:,None]&g.ANNUAL_WEIGHT_L2.gt(0).to_numpy()[:,None]);y0=orig.copy();y0[~q]=np.nan
 codes,uu=pd.factorize(pd.MultiIndex.from_arrays([g.STRATA,g.PSU]),sort=False)
 su=np.asarray(uu.get_level_values(0));groups=[np.where(su==s)[0] for s in np.unique(su)]
 idx=[colsX.index('help_c'),colsX.index('no_close')];wrect=g.ANNUAL_WEIGHT_R2.to_numpy(float);wl2=g.ANNUAL_WEIGHT_L2.to_numpy(float)
 sens={name:([],[]) for name in ('MAR','MNAR_all_missing_more_severe_1','MNAR_all_missing_less_severe_1','MNAR_low_resources_more_severe_1','MNAR_high_resources_more_severe_1')}
 for m in range(M):
  rng=np.random.default_rng(20261016+int(c)*1000+m)
  Y=y0.copy()
  for j in range(3):
   sel=q[:,j];Y[~sel,j]=pmm(X[sel],X[~sel],Y[sel,j],wl2[sel],rng)
  for sweep in range(SWEEPS):
   for j in range(3):
    sel=q[:,j];XX=np.column_stack((X,Y[:,[v for v in range(3) if v!=j]]))
    Y[~sel,j]=pmm(XX[sel],XX[~sel],Y[sel,j],wl2[sel],rng)
   if sweep in (0,SWEEPS-1):
    traces.append({'country':names[c],'m':m+1,'sweep':sweep+1,**{'imputed_'+ycols[j]+'_mean':float(Y[~q[:,j],j].mean()) for j in range(3)}})
  # On original LONELY scale HIGH=LESS lonely; severity +1 corresponds to original score -1.
  missing_mask=~q[:,0]
  low_resource=g.PEOPLE_HELP_Y1.le(4).to_numpy() | g.CLOSE_TO_Y1.eq(2).to_numpy()
  high_resource=g.PEOPLE_HELP_Y1.ge(7).to_numpy() & g.CLOSE_TO_Y1.eq(1).to_numpy()
  scenarios={'MAR':None,'MNAR_all_missing_more_severe_1':(missing_mask,-1.0),
             'MNAR_all_missing_less_severe_1':(missing_mask,1.0),
             'MNAR_low_resources_more_severe_1':(missing_mask & low_resource,-1.0),
             'MNAR_high_resources_more_severe_1':(missing_mask & high_resource,-1.0)}
  for smethod,alter in scenarios.items():
   yy=Y[:,0].copy()
   if alter is not None:
    mask,delta=alter; yy[mask]=np.clip(yy[mask]+delta,0,10)
   b,v=taylor(X,yy,wrect,codes,len(uu),groups)
   sens[smethod][0].append(b[idx]);sens[smethod][1].append(v[idx])
 for meth,(BB,VV) in sens.items():
  B=np.asarray(BB);V=np.asarray(VV);mean=B.mean(axis=0);within=V.mean(axis=0);between=B.var(axis=0,ddof=1);total=within+(1+1/M)*between
  for k,term in enumerate(['help_c','no_close']):
   entry={'method':meth,'country':names[c],'term':term,'n_baseline':n,'n_observed_lonely':int(q[:,0].sum()),'n_imputed_lonely':int((~q[:,0]).sum()),'estimate':float(mean[k]),'se_rubin':float(np.sqrt(total[k])),'within_var':float(within[k]),'between_var':float(between[k]),'FMI_approx':float((1+1/M)*between[k]/max(1e-15,total[k]))}
   out.append(entry)
 missing.append({'country':names[c],'n_baseline':n,**{'observed_'+ycols[j]:int(q[:,j].sum()) for j in range(3)},**{'missing_'+ycols[j]:int((~q[:,j]).sum()) for j in range(3)}})
 print(f'{ic:02d}/23 {names[c]:<18} n={n:>6} lonely-missing={(~q[:,0]).sum():>6} elapsed={time.time()-START:.0f}s',flush=True)

rr=pd.DataFrame(out);rr.to_csv(O/'threevar_mice_country.csv',index=False)
pd.DataFrame(traces).to_csv(O/'threevar_mice_traces.csv',index=False)
pd.DataFrame(missing).to_csv(O/'threevar_mice_missingness.csv',index=False)
met=[{'method':mm,**meta(g,term)} for (mm,term),g in rr.groupby(['method','term'])]
old=pd.read_csv(os.environ.get('GFS_ARCHIVE_COMPARE',str(BASE/'legacy'/'pmm_meta_comparison.csv')))
for _,r in old[old.method.isin(('loneliness_only_L2_complete_case','20_single_outcome_PMM'))].iterrows():
 met.append({'method':r['method'],'term':r['term'],'k':int(r.k),'beta_original':r.meta_b,'SE_modified_HK':r.se_hk,'CI_original_low':r.CI_low,'CI_original_high':r.CI_high,'p':r.p,'tau2':r.tau2})
mm=pd.DataFrame(met);mm['beta_severity']=-mm.beta_original;mm['CI_severity_low']=-mm.CI_original_high;mm['CI_severity_high']=-mm.CI_original_low
mm.to_csv(O/'mice_meta_comparison_and_direction.csv',index=False)
log={'input_sha256':hashlib.sha256(Path(SRC).read_bytes()).hexdigest(),'baseline_n':len(d),'country_k':len(names),'M':M,'chained_sweeps':SWEEPS,'pmm_k':5,'target_variables':ycols,'seconds':time.time()-START,'notes':['Targeted three-variable PMM sensitivity, NOT official full GFS MICE','All baseline predictors are complete; none imputed','L2 used in donor regression; R2 used in full baseline regressions','MAR assumption untestable; exploratory sensitivity: all missing original loneliness +/-1, and selective original loneliness -1 among low/high social resources','Taylor design SE in Python, NOT independent R survey','20 completed datasets, 5 PMM sweeps each']}
(O/'threevar_mice_audit.json').write_text(json.dumps(log,indent=2))
print(mm.to_string(index=False),flush=True);print(json.dumps(log,indent=2),flush=True)
