import pandas as pd
from pathlib import Path
import sys, hashlib
ROOT=Path(__file__).resolve().parent
if len(sys.argv) < 2: raise SystemExit('Usage: python prepare_sample.py /path/to/gfs_all_countries_wave2.csv')
p=sys.argv[1]
with open(p,'rb') as sf:
 h=hashlib.sha256()
 for buf in iter(lambda: sf.read(2**20),b''): h.update(buf)
assert h.hexdigest()=='3d2533f99e55fe3f73e3bfed6648304196a003494ed4f5fed36cee2ef0abee47', 'Unexpected input data SHA256; stop and verify GFS release'
print('Source GFS SHA256 verified')
cols=['COUNTRY','WAVE_Y2','ANNUAL_WEIGHT_L2','ANNUAL_WEIGHT_R2','STRATA','PSU','PEOPLE_HELP_Y1','CLOSE_TO_Y1','LONELY_Y1','LONELY_Y2','MENTAL_HEALTH_Y1','AGE_Y1','GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1','CONTENT_Y1','SAT_RELATNSHP_Y1']
d=pd.read_csv(p,usecols=cols,low_memory=False)
for col in cols:
 if col not in ['PSU','STRATA']: d[col]=pd.to_numeric(d[col],errors='coerce')
mask=(d.PEOPLE_HELP_Y1.between(0,10)&d.CLOSE_TO_Y1.isin([1,2])&d.LONELY_Y1.between(0,10)&d.LONELY_Y2.between(0,10)&d.MENTAL_HEALTH_Y1.between(0,10)&d.AGE_Y1.between(18,99)&d.GENDER.isin([1,2,3])&d.EDUCATION_3_Y1.isin([1,2,3])&d.INCOME_FEELINGS_Y1.isin([1,2,3,4])&d.CONTENT_Y1.between(0,10)&d.SAT_RELATNSHP_Y1.between(0,10)&(d.WAVE_Y2==2)&(d.ANNUAL_WEIGHT_L2>0)&(d.ANNUAL_WEIGHT_R2>0)&d.STRATA.notna()&d.PSU.notna())
s=d.loc[mask].copy()
print('shape',d.shape,'eligible',s.shape,'country',s.COUNTRY.nunique(),'weights range:',s.ANNUAL_WEIGHT_L2.min(),s.ANNUAL_WEIGHT_L2.max())
print('gender',s.GENDER.value_counts().to_dict())
print('age',s.AGE_Y1.describe().to_dict())
print('loneliness 1',s.LONELY_Y1.describe().to_dict())
print('n by country',s.COUNTRY.value_counts().sort_index().to_dict())
assert s.shape[0]==125754 and s.COUNTRY.nunique()==23
s.to_pickle(ROOT/'eligible.pkl')
