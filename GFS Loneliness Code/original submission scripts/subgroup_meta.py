import numpy as np,pandas as pd,json
from scipy.stats import t
from scipy.optimize import brentq
from pathlib import Path
O=Path('/mnt/data/gfs_phase4_archive_work/new_sensitivity')
r=pd.read_csv('/mnt/data/R_survey_by_country.csv')
mis=pd.read_csv('/mnt/data/gfs_phase4_archive_work/prior/legacy/country_missingness.csv')

def pmhk(g):
 b=g.beta_original.to_numpy();v=g.SE_survey.to_numpy()**2;k=len(b)
 if k<3:return None
 def q(tau):
  w=1/(v+tau);mu=np.dot(w,b)/sum(w);return np.dot(w,(b-mu)**2)
 tau=0 if q(0)<=k-1 else brentq(lambda x:q(x)-k+1,0,1e6,xtol=1e-14)
 w=1/(v+tau);mu=np.dot(w,b)/sum(w);se=np.sqrt(max(1,q(tau)/(k-1))/sum(w));ci=mu+t.ppf([.025,.975],k-1)*se
 return {'k':k,'beta_severity':-mu,'CI_severity_low':-ci[1],'CI_severity_high':-ci[0],'tau2':tau}
rows=[]
for term in ('help_c','no_close'):
 g=r.query('term==@term').merge(mis[['country','pct_outcome_missing']],on='country')
 conditions={'all_23':np.full(len(g),True), 'exclude_n_lt1000':g.n.ge(1000), 'exclude_attrition_gt60pct':g.pct_outcome_missing.le(60)}
 for label,cond in conditions.items():
  rows.append({'scenario':label,'term':term,**pmhk(g.loc[cond])})
 for country in g.country:
  rows.append({'scenario':'leave_one_out_'+country,'term':term,**pmhk(g.loc[g.country.ne(country)])})
s=pd.DataFrame(rows);s.to_csv(O/'exclude_and_loo_meta.csv',index=False)
print(s[s.scenario.isin(('all_23','exclude_n_lt1000','exclude_attrition_gt60pct'))].to_string(index=False))
for term,dd in s[s.scenario.str.startswith('leave_one_out')].groupby('term'):
 print(term,'LOO range',dd.beta_severity.min(),dd.beta_severity.max(),'all CI exclude zero', ((dd.CI_severity_high<0)|(dd.CI_severity_low>0)).all())
