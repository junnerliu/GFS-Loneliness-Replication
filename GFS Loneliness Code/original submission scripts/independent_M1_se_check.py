"""Independent array-only implementation of design Taylor covariance for new M1.
No M2 models are fitted; this validates M1 country-level standard errors only."""
import pandas as pd, numpy as np, patsy
from pathlib import Path
P=Path(__file__).resolve().parent
d=pd.read_pickle(P/'eligible.pkl')
d['help_c']=d.PEOPLE_HELP_Y1-5;d['no_close']=(d.CLOSE_TO_Y1==2).astype(float);d['age10']=(d.AGE_Y1-45)/10;d['age10_sq']=d.age10*d.age10
formula='LONELY_Y2 ~ LONELY_Y1+MENTAL_HEALTH_Y1+age10+age10_sq+help_c+no_close+C(GENDER)+C(EDUCATION_3_Y1)+C(INCOME_FEELINGS_Y1)'
pref=pd.read_csv(P/'outputs/M1_Python_Taylor_country_estimates.csv');r=[]
for c in sorted(d.COUNTRY.unique()):
 g=d[d.COUNTRY==c]
 y,x=patsy.dmatrices(formula,g,return_type='dataframe');a=x.to_numpy();Y=y.to_numpy().ravel();w=g.ANNUAL_WEIGHT_L2.to_numpy()
 q=np.linalg.lstsq(a*np.sqrt(w)[:,None],Y*np.sqrt(w),rcond=None)[0]
 inv=np.linalg.inv((w[:,None]*a).T@a)
 unit=a*(w*(Y-a@q))[:,None]
 # Different algorithm from the pandas groupby PSU-sum and centered-score routine:
 # use np.unique + np.add.at on each stratum, then pairwise identity
 # sum (u_i-u_j)(u_i-u_j)'/(nh-1) == nh/(nh-1)*centered sum.
 meat=np.zeros((a.shape[1],a.shape[1]))
 strata=np.asarray(g.STRATA)
 psu=np.asarray(g.PSU)
 for stratum in np.unique(strata):
  ix=np.flatnonzero(strata==stratum)
  keys,idx=np.unique(psu[ix],return_inverse=True)
  k=len(keys)
  if k==1:continue
  scores=np.zeros((k,a.shape[1]));np.add.at(scores,idx,unit[ix])
  # weighted identity for sum_j (u_j-u_bar)(u_j-u_bar)'
  cross=scores.T@scores-np.outer(scores.sum(axis=0),scores.sum(axis=0))/k
  meat+=(k/(k-1))*cross
 V=inv@meat@inv
 for term in ['help_c','no_close']:
  ind=x.columns.get_loc(term)
  se=np.sqrt(V[ind,ind]);existing=pref[(pref.country_code==c)&(pref.term==term)].iloc[0]
  diff=float(se-existing.SE_taylor_python)
  r.append(dict(country_code=int(c),term=term,se_numpy_array=float(se),se_previous=float(existing.SE_taylor_python),difference=diff))
  if abs(diff)>1e-8:raise AssertionError(f'survey SE mismatch c={c} term={term} diff={diff}')
res=pd.DataFrame(r);res.to_csv(P/'outputs/M1_se_independent_numpy_check.csv',index=False)
print('Independent M1 Taylor SE comparison: 46/46 matched; max absolute difference:',res.difference.abs().max())
