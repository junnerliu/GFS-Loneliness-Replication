import pandas as pd, numpy as np, json, hashlib, csv, os
from scipy.stats import t
from scipy.optimize import brentq
from pathlib import Path
P=Path('/mnt/data');O=Path('/mnt/data/gfs_phase4_archive_work'); base=O/'prior/legacy/corrected_complete_country.csv'
r=pd.read_csv(P/'R_survey_by_country.csv'); chk=pd.read_csv(P/'R_design_check.csv');meta=pd.read_csv(P/'R_survey_meta.csv'); comp=pd.read_csv(P/'R_vs_Python_country_comparison.csv'); prev=pd.read_csv(base)
assert not r.duplicated(['country','term']).any()
assert len(r)==46 and len(chk)==23 and len(meta)==2 and len(comp)==46
assert (r.groupby('country').size()==2).all()
assert chk.n.sum()==125754
assert r.merge(chk[['country','n']],on='country',suffixes=('','_chk')).eval('n==n_chk').all()
x=r.merge(prev,on=['country','term'],suffixes=('_r','_py'),validate='one_to_one')
print('COMPARE columns',x.columns.to_list())
for lab,a,b in [('country beta','beta_original','b'),('country SE','SE_survey','se_taylor')]:
 d=np.abs(x[a]-x[b]); print(lab,'max',d.max(),'mean',d.mean(),'max country',x.loc[d.idxmax(),['country','term']].to_dict())
print('SUM',chk.n.sum(),'design sample check',chk[['country','n','design_df','strata','psus']].to_string(index=False))
# compute independent MP-HK from underlying R country estimate; no dependencies on legacy and see if R meta output correct
out=[]
for term,g in r.groupby('term',sort=False):
 b=g.beta_original.values;v=g.SE_survey.values**2;k=len(b)
 def q(tau2):
  w=1/(v+tau2);m=np.dot(w,b)/sum(w);return float(sum(w*(b-m)**2))
 tau2=0 if q(0)<=k-1 else brentq(lambda xx:q(xx)-(k-1),0,1e8,xtol=1e-14)
 w=1/(v+tau2); mu=np.dot(w,b)/sum(w);Qr=q(tau2);se=np.sqrt(max(1,Qr/(k-1))/sum(w)); crit=t.ppf(.975,k-1)
 wf=1/v;mf=np.dot(wf,b)/sum(wf);q0=sum(wf*(b-mf)**2);i2=100*max(0,(q0-k+1)/q0)
 pi=t.ppf(.975,k-2)*np.sqrt(tau2+se**2)
 s=meta.query('term==@term').iloc[0]
 print(term, 'RECOMPUTE',mu,se,tau2,i2,'vs R',s.meta_beta_original,s.se_modified_HK,s.tau2_PM,s.I2_pct)
 for label,a,c in [('beta',mu,s.meta_beta_original),('se',se,s.se_modified_HK),('tau2',tau2,s.tau2_PM),('I2',i2,s.I2_pct),('ci_l',mu-crit*se,s.CI_original_low),('ci_h',mu+crit*se,s.CI_original_high),('pi_l',mu-pi,s.PI_original_low),('pi_h',mu+pi,s.PI_original_high)]:
  if abs(a-c)>1e-6: print('FAIL',term,label,abs(a-c))
 out.append(dict(term=term,mu=mu,se=se,ci_low=mu-crit*se,ci_high=mu+crit*se,tau2=tau2,I2=i2,PI_low=mu-pi,PI_high=mu+pi,point_n=int((g.beta_original*0+g.n).sum())))
assert not r.isna().any().any() and not meta.isna().any().any()
assert np.max(np.abs(x.beta_original-x.b))<1e-10 and np.max(np.abs(x.SE_survey-x.se_taylor))<1e-10
assert (x.n_r==x.n_py).all()
assert np.max(np.abs(comp.diff_beta))<1e-10 and np.max(np.abs(comp.diff_se))<1e-10
assert (comp['n.x']==comp['n.y']).all()
sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [P/'R_design_check.csv',P/'R_survey_by_country.csv',P/'R_survey_meta.csv',P/'R_vs_Python_country_comparison.csv']}
res={'files_sha256':sha, 'row_counts':{'by_country':len(r),'design_check':len(chk),'meta':len(meta),'comparison':len(comp)},'sum_n':int(chk.n.sum()),'max_country_beta_difference':float(np.max(abs(x.beta_original-x.b))),'max_country_se_difference':float(np.max(abs(x.SE_survey-x.se_taylor))),'max_comparison_beta_difference':float(np.max(abs(comp.diff_beta))),'max_comparison_se_difference':float(np.max(abs(comp.diff_se))),'meta_recomputed':out,'r_result_evidence':'user-provided R terminal logs plus four source CSV files; computations independently compared to archived Python reference'}
(O/'r_independent_validation.json').write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding='utf8'); print('\n'+json.dumps(res,ensure_ascii=False,indent=2))
