#!/usr/bin/env python3
"""GFS M1-only and Table 1 companion; DOES NOT fit/re-fit the archived M2.

Inputs: previously eligible exact-125754 Wave 1-2 subset reconstructed using
2026-10-16 R verification script criteria, and prior archived M2 *summary only*
for validating PM + modified HK algorithm. No M2 survey model fitting occurs.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import t
from statsmodels.regression.linear_model import WLS
import patsy

ROOT=Path(__file__).resolve().parent
ARCH=ROOT/'archived_M2_R_reference'
OUT=ROOT/'outputs'
OUT.mkdir(parents=True,exist_ok=True)
D=pd.read_pickle(ROOT/'eligible.pkl')
COUNTRY={1:'Argentina',2:'Australia',3:'Brazil',4:'Egypt',5:'Germany',6:'India',7:'Indonesia',8:'Israel',9:'Japan',10:'Kenya',11:'Mexico',12:'Nigeria',13:'Philippines',14:'Poland',16:'South Africa',17:'Spain',18:'Tanzania',19:'Turkiye',20:'United Kingdom',22:'United States',23:'Sweden',24:'Hong Kong',25:'China'}
assert len(D)==125754 and D.COUNTRY.nunique()==23 and set(D.COUNTRY.astype(int).unique())==set(COUNTRY)
arch_design=pd.read_csv(ARCH/'01_Independent_R_survey'/'R_design_check.csv')
arch_bycountry=pd.read_csv(ARCH/'01_Independent_R_survey'/'R_survey_by_country.csv')
arch_meta=pd.read_csv(ARCH/'01_Independent_R_survey'/'R_survey_meta.csv')


def pm_hk(betas,ses):
    """Exactly the published archive R script formula, applied to new M1 only.
    May also be unit-tested on archived M2 aggregate betas (not re-fitted)."""
    beta=np.asarray(betas,dtype=float); se=np.asarray(ses,dtype=float)
    k=len(beta); v=se*se
    assert k>2 and np.all(se>0)
    def Q(tau2):
        w=1/(v+tau2); mu=np.dot(w,beta)/w.sum()
        return np.dot(w,(beta-mu)**2)
    if Q(0)<=k-1:tau2=0.
    else:
        upper=0.01
        while Q(upper)>k-1:
            upper*=2
            if upper>1e7:raise ValueError('PM root not bounded')
        tau2=brentq(lambda q:Q(q)-(k-1),0,upper,xtol=1e-14)
    w=1/(v+tau2)
    mu=np.dot(w,beta)/w.sum()
    qre=np.dot(w,(beta-mu)**2)
    semhk=np.sqrt(max(1.,qre/(k-1))/w.sum())
    critical=t.ppf(.975,df=k-1)
    fixed_w=1/v
    fixed_mu=np.dot(fixed_w,beta)/fixed_w.sum()
    q0=np.dot(fixed_w,(beta-fixed_mu)**2)
    i2=100*max(0.,(q0-(k-1))/q0) if q0>0 else 0
    pi_crit=t.ppf(.975,df=k-2)
    pi_half=pi_crit*np.sqrt(tau2+semhk*semhk)
    return {'k':k,'beta_original':mu,'SE_modified_HK':semhk,'CI_original_low':mu-critical*semhk,'CI_original_high':mu+critical*semhk,'tau2_PM':tau2,'I2_pct':i2,'PI_original_low':mu-pi_half,'PI_original_high':mu+pi_half}

# Verify meta method on previously archived M2 coefficient-and-SE file ONLY.
checks=[]
for term in ['help_c','no_close']:
    z=arch_bycountry.query('term == @term')
    q=pm_hk(z.beta_original.to_numpy(),z.SE_survey.to_numpy())
    a=arch_meta.query('term == @term').iloc[0]
    mapcols={'meta_beta_original':'beta_original','se_modified_HK':'SE_modified_HK','CI_original_low':'CI_original_low','CI_original_high':'CI_original_high','tau2_PM':'tau2_PM','I2_pct':'I2_pct','PI_original_low':'PI_original_low','PI_original_high':'PI_original_high'}
    for key,val in mapcols.items():
        diff=abs(float(a[key])-q[val]);checks.append({'term':term,'quantity':key,'difference':diff})
        if diff>5e-9:raise AssertionError(f'PM validation failed {term} {key}: {diff}')
pd.DataFrame(checks).to_csv(OUT/'meta_algorithm_validation_using_saved_M2.csv',index=False)

D['help_c']=D.PEOPLE_HELP_Y1-5
D['no_close']=(D.CLOSE_TO_Y1==2).astype(float)
D['age10']=(D.AGE_Y1-45)/10
D['age10_sq']=D.age10**2
# Original GFS direction, high = LESS lonely. Negative sign converts to severity.
formula=('LONELY_Y2 ~ LONELY_Y1 + MENTAL_HEALTH_Y1 + age10 + age10_sq + '
         'help_c + no_close + C(GENDER) + C(EDUCATION_3_Y1) + C(INCOME_FEELINGS_Y1)')
country_rows=[]; diag=[]
for country_id in sorted(COUNTRY):
    z=D[D.COUNTRY==country_id].copy()
    y,X=patsy.dmatrices(formula,z,return_type='dataframe')
    xa=X.to_numpy(dtype=float);ya=y.to_numpy(dtype=float).ravel()
    w=z.ANNUAL_WEIGHT_L2.to_numpy(dtype=float)
    sqrtw=np.sqrt(w)
    bw=np.linalg.lstsq(xa*sqrtw[:,None],ya*sqrtw,rcond=None)[0]
    # Distinct Python estimation route: statsmodels WLS compared with weighted QR.
    bsm=WLS(ya,xa,weights=w).fit().params
    max_diff=float(np.max(np.abs(bw-bsm)))
    if max_diff>1e-7:raise AssertionError(f'WLS vs QR discrepancy in {country_id}: {max_diff}')
    resid=ya-xa@bw
    xtwx=xa.T@(xa*w[:,None]);bread=np.linalg.inv(xtwx)
    score=(xa*(w*resid)[:,None])
    cells=pd.DataFrame(score,columns=[f'U{i}' for i in range(xa.shape[1])])
    cells['stratum']=z.STRATA.to_numpy()
    cells['psu']=z.PSU.to_numpy()
    psus=cells.groupby(['stratum','psu'],sort=False).sum()
    meat=np.zeros_like(xtwx)
    singleton=0
    for _, scores in psus.groupby(level=0,sort=False):
        v=scores.to_numpy()
        nh=v.shape[0]
        if nh<2:
            singleton+=1
            continue  # survey.lonely.psu='certainty' convention
        vc=v-v.mean(axis=0,keepdims=True)
        meat+=(nh/(nh-1))*vc.T@vc
    V=bread@meat@bread
    se=np.sqrt(np.diag(V))
    if not np.all(np.isfinite(se)):raise AssertionError(f'bad SE country {country_id}')
    ad=arch_design.loc[arch_design.country_code==country_id].iloc[0]
    if len(z)!=int(ad['n']) or psus.shape[0]-psus.index.get_level_values(0).nunique()!=int(ad['design_df']):
        raise AssertionError(f'Design mismatch {country_id}: n {len(z)}, design df {psus.shape[0]-psus.index.get_level_values(0).nunique()}')
    for term in ['help_c','no_close']:
        j=X.columns.get_loc(term)
        country_rows.append({'country':COUNTRY[country_id],'country_code':country_id,'term':term,'n':len(z),'beta_original':float(bw[j]),'SE_taylor_python':float(se[j]),'beta_severity':float(-bw[j]),'CI_severity_normal_low':float(-bw[j]-1.96*se[j]),'CI_severity_normal_high':float(-bw[j]+1.96*se[j])})
    diag.append({'country':COUNTRY[country_id],'country_code':country_id,'n':len(z),'p':xa.shape[1],'design_df':int(ad['design_df']),'strata':int(psus.index.get_level_values(0).nunique()),'psus':len(psus),'singleton_strata':singleton,'condition_number':float(np.linalg.cond(xtwx)),'max_abs_beta_discrepancy_QR_vs_WLS':max_diff,'min_beta_se':float(se.min())})
    print('M1',COUNTRY[country_id],len(z),'p',xa.shape[1],'df',int(ad.design_df),'singleton',singleton,'help b',round(float(bw[X.columns.get_loc('help_c')]),4),'conf b',round(float(bw[X.columns.get_loc('no_close')]),4),flush=True)
res=pd.DataFrame(country_rows)
res.to_csv(OUT/'M1_Python_Taylor_country_estimates.csv',index=False)
pd.DataFrame(diag).to_csv(OUT/'M1_design_and_numerical_diagnostics.csv',index=False)
assert len(res)==46 and res.n.groupby(res.country).first().sum()==125754
metas=[]
for term in ['help_c','no_close']:
    z=res.query('term == @term')
    m=pm_hk(z.beta_original,z.SE_taylor_python)
    m.update({'term':term,'model':'M1_NEW_PYTHON','beta_severity':-m['beta_original'],'CI_severity_low':-m['CI_original_high'],'CI_severity_high':-m['CI_original_low'],'PI_severity_low':-m['PI_original_high'],'PI_severity_high':-m['PI_original_low']})
    metas.append(m)
meta_m1=pd.DataFrame(metas)
meta_m1.to_csv(OUT/'M1_Python_PM_modifiedHK_meta.csv',index=False)

# Table 1: weighted within each of 23 populations using L2. Equal arithmetic
# mean of population-level weighted proportions/means; NOT globally representative.
continuous=[('Age at Wave 1 (years)','AGE_Y1',1),('Wave 1 loneliness severity (0-10)','LONELY_Y1',-1),('Wave 2 loneliness severity (0-10)','LONELY_Y2',-1),('Wave 1 mental health (0-10)','MENTAL_HEALTH_Y1',1),('Perceived help availability (0-10)','PEOPLE_HELP_Y1',1),('Contentment with relationships (0-10)','CONTENT_Y1',1),('Relationship satisfaction (0-10)','SAT_RELATNSHP_Y1',1)]
catvars=[('Gender: male','GENDER',1),('Gender: female','GENDER',2),('Gender: other','GENDER',3),('Education: elementary or less','EDUCATION_3_Y1',1),('Education: secondary/some postsecondary','EDUCATION_3_Y1',2),('Education: 4-year postsecondary or higher','EDUCATION_3_Y1',3),('Income: living comfortably','INCOME_FEELINGS_Y1',1),('Income: getting by','INCOME_FEELINGS_Y1',2),('Income: finding it difficult','INCOME_FEELINGS_Y1',3),('Income: finding it very difficult','INCOME_FEELINGS_Y1',4),('Close confidant present','CLOSE_TO_Y1',1),('No close confidant','CLOSE_TO_Y1',2)]
X=D.copy()
X['severity1']=10-X.LONELY_Y1
X['severity2']=10-X.LONELY_Y2
# For summary calculate normalized weights with exactly equal total weight per country.
X['weight_eqpop']=X.ANNUAL_WEIGHT_L2/X.groupby('COUNTRY').ANNUAL_WEIGHT_L2.transform('sum')
assert abs(X.weight_eqpop.sum()-23)<1e-8
rows=[];bycountry=[]
for label,col,sgn in continuous:
    val=(10-X[col]) if sgn==-1 else X[col]
    arr=val.to_numpy(float)
    um=arr.mean();usd=arr.std(ddof=1)
    ew=X.weight_eqpop.to_numpy(float)/23
    wm=float(ew@arr)
    wsd=float(np.sqrt(max(0.,(ew@(arr*arr)) - wm**2)))
    rows.append({'type':'continuous','variable':label,'unweighted_n':len(X),'unweighted_mean':um,'unweighted_sd':usd,'unweighted_n_category':np.nan,'unweighted_percent':np.nan,'equal_pop_weighted_mean':wm,'equal_pop_weighted_sd':wsd,'equal_pop_weighted_percent':np.nan})
for label,col,code in catvars:
    mask=(X[col]==code).astype(float)
    n=int(mask.sum()); p=100*n/len(X)
    wp=float((X.weight_eqpop*mask).sum()/23*100)
    rows.append({'type':'categorical','variable':label,'unweighted_n':len(X),'unweighted_mean':np.nan,'unweighted_sd':np.nan,'unweighted_n_category':n,'unweighted_percent':p,'equal_pop_weighted_mean':np.nan,'equal_pop_weighted_sd':np.nan,'equal_pop_weighted_percent':wp})
summary=pd.DataFrame(rows)
summary.to_csv(OUT/'Table1_Characteristics_Summary.csv',index=False)
for country_id,g in X.groupby('COUNTRY',sort=True):
    ww=g.ANNUAL_WEIGHT_L2.to_numpy(float);ww/=ww.sum()
    y={'country_code':int(country_id),'country':COUNTRY[int(country_id)],'n':len(g),'sum_L2_weight':float(g.ANNUAL_WEIGHT_L2.sum())}
    for label,col,sgn in continuous:
        a=(10-g[col].to_numpy(float)) if sgn==-1 else g[col].to_numpy(float)
        mu=float(ww@a);var=float(np.dot(ww,(a-mu)**2))
        y[col+'_mean_severity' if sgn==-1 else col+'_mean']=mu
        y[col+'_sd_severity' if sgn==-1 else col+'_sd']=np.sqrt(var)
    for label,col,code in catvars:
        y[col+'_cat'+str(code)+'_weighted_pct']=float(100*ww@(g[col].to_numpy()==code))
    bycountry.append(y)
countrydesc=pd.DataFrame(bycountry)
countrydesc.to_csv(OUT/'Table1_Characteristics_Country_Weighted.csv',index=False)

# Independent cross-check: aggregation by 23 country-level weighted means and
# direct calculation with equal-population normalized weights must agree.
for label,col,sgn in continuous:
    field=col+'_mean_severity' if sgn==-1 else col+'_mean'
    a=float(countrydesc[field].mean())
    b=float(summary.loc[summary.variable==label,'equal_pop_weighted_mean'].iloc[0])
    if not np.isclose(a,b,rtol=0,atol=1e-9):raise AssertionError('Description inconsistency:'+label)
for label,col,code in catvars:
    field=col+'_cat'+str(code)+'_weighted_pct'
    a=float(countrydesc[field].mean())
    b=float(summary.loc[summary.variable==label,'equal_pop_weighted_percent'].iloc[0])
    if not np.isclose(a,b,rtol=0,atol=1e-9):raise AssertionError('Description inconsistency:'+label)

# Verify sums of mutually exclusive categories 100% (both raw and equal country).
for group in [['Gender: male','Gender: female','Gender: other'],['Education: elementary or less','Education: secondary/some postsecondary','Education: 4-year postsecondary or higher'],['Income: living comfortably','Income: getting by','Income: finding it difficult','Income: finding it very difficult'],['Close confidant present','No close confidant']]:
    for key in ['unweighted_percent','equal_pop_weighted_percent']:
        z=summary[summary.variable.isin(group)][key].sum()
        if abs(z-100)>1e-8:raise AssertionError(f'Category share {group} {key} {z}')

compare=[]
for term in ['help_c','no_close']:
    a=arch_meta[arch_meta.term==term].iloc[0]
    b=meta_m1[meta_m1.term==term].iloc[0]
    compare.append({'resource':term,
                    'M1_beta_severity_new_Python':b.beta_severity,'M1_CI_low_new_Python':b.CI_severity_low,'M1_CI_high_new_Python':b.CI_severity_high,
                    'M2_beta_severity_archived_R':a.beta_severity,'M2_CI_low_archived_R':a.CI_severity_low,'M2_CI_high_archived_R':a.CI_severity_high,
                    'M1_minus_M2_beta_point_difference':b.beta_severity-a.beta_severity,'note':'Descriptive difference between nested model coefficients; no causal or mediation inference'})
pd.DataFrame(compare).to_csv(OUT/'M1_M2_Descriptive_Comparison_DO_NOT_REESTIMATE_M2.csv',index=False)
summaryjson={'eligible_n':len(X),'populations':len(COUNTRY),'M1_Python_crosscheck_max_abs_beta':max(x['max_abs_beta_discrepancy_QR_vs_WLS'] for x in diag),'PM_algorithm_max_abs_archive_M2_diff':max(x['difference'] for x in checks),'R_survey_M1_independent_check':'NOT YET PERFORMED; Rscript unavailable here', 'country_design_n_matched':True,'Table1_unweighted_and_equal_pop_weighted_aggregate_checks':True}
(OUT/'verification_status.json').write_text(json.dumps(summaryjson,indent=2,ensure_ascii=False),encoding='utf-8')
print('M1 META\n',meta_m1.to_string(index=False))
print('TABLE1\n',summary[['variable','unweighted_mean','unweighted_sd','unweighted_n_category','unweighted_percent','equal_pop_weighted_mean','equal_pop_weighted_sd','equal_pop_weighted_percent']].to_string(index=False))
print('VERIFICATION',summaryjson)
