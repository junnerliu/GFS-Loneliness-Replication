"""Independent Python numerical check of M3 survey Taylor standard errors:
WLS from statsmodels and a vectorized PSU-within-stratum score aggregation.
This is NOT independent R replication.
"""
from pathlib import Path
import numpy as np,pandas as pd,patsy
from statsmodels.regression.linear_model import WLS
root=Path(__file__).resolve().parent; ref=pd.read_csv(root/'outputs/M3_Python_Country_Interactions.csv')
d=pd.read_pickle(root/'eligible.pkl')
d['help_c']=d.PEOPLE_HELP_Y1-5;d['no_close']=(d.CLOSE_TO_Y1==2).astype(int)
d['interaction']=d.help_c*d.no_close;d['age10']=(d.AGE_Y1-45)/10;d['age10_sq']=d.age10**2
f=('LONELY_Y2 ~ LONELY_Y1 + MENTAL_HEALTH_Y1 + age10 + age10_sq + '
 'CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + interaction + '
 'C(GENDER) + C(EDUCATION_3_Y1) + C(INCOME_FEELINGS_Y1)')
rows=[]
for cid,z in d.groupby('COUNTRY',sort=True):
 y,x=patsy.dmatrices(f,z,return_type='dataframe');a=x.to_numpy(float);b=y.to_numpy(float).ravel();w=z.ANNUAL_WEIGHT_L2.to_numpy(float)
 fit=WLS(b,a,weights=w).fit();coef=fit.params;v=z.STRATA.astype(str).to_numpy();p=z.PSU.astype(str).to_numpy()
 u=a*(w*(b-a@coef))[:,None]
 tmp=pd.DataFrame(u);tmp['strata']=v;tmp['psu']=p
 agg=tmp.groupby(['strata','psu'],sort=False).sum(numeric_only=True)
 V=np.zeros((a.shape[1],a.shape[1]))
 for _,g in agg.groupby(level=0,sort=False):
  h=g.to_numpy(dtype=float);nh=len(h)
  if nh<2:continue
  m=h.mean(axis=0);V+=nh/(nh-1)*((h-m).T@(h-m))
 bread=np.linalg.inv(a.T@(a*w[:,None]));cov=bread@V@bread
 j=x.columns.get_loc('interaction');se=float(np.sqrt(cov[j,j]));b=float(coef[j])
 r=ref.loc[ref.country_code==cid].iloc[0]
 rows.append(dict(country_code=int(cid),country=r.country,n=len(z),beta_original_v2=b,SE_taylor_python_v2=se,
    ref_beta_original=r.beta_original,ref_se=r.SE_taylor_python,abs_delta_beta=abs(b-r.beta_original),abs_delta_se=abs(se-r.SE_taylor_python)))
q=pd.DataFrame(rows);q.to_csv(root/'outputs/M3_Independent_Python_SE_Check.csv',index=False)
print('All countries',len(q),'max beta difference',q.abs_delta_beta.max(),'max se difference',q.abs_delta_se.max())
assert len(q)==23 and q.abs_delta_beta.max()<1e-7 and q.abs_delta_se.max()<1e-7
