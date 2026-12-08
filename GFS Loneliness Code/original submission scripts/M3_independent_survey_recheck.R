#!/usr/bin/env Rscript
# Independent R survey check for the exploratory M3 interaction ONLY.
# The independently R-verified M1/M2 regressions are not refitted.
# Usage:
#   Rscript M3_independent_survey_recheck.R gfs_all_countries_wave2.csv output_directory M3_Python_Country_Interactions.csv [M3_Python_Interaction_Meta.csv]
args <- commandArgs(trailingOnly=TRUE)
if(length(args)<3) stop('Usage: Rscript M3_independent_survey_recheck.R raw.csv outdir python_country.csv [python_meta.csv]')
if(!requireNamespace('survey',quietly=TRUE)) stop('Install survey: install.packages("survey")')
source_file<-normalizePath(args[1], mustWork=TRUE)
outdir<-args[2];dir.create(outdir,recursive=TRUE,showWarnings=FALSE)
python_country_file<-normalizePath(args[3],mustWork=TRUE)
python_meta_file<-if(length(args)>=4)normalizePath(args[4],mustWork=TRUE)else NA_character_
options(survey.lonely.psu='certainty', survey.adjust.domain.lonely=TRUE)
vars<-c('COUNTRY','WAVE_Y2','ANNUAL_WEIGHT_L2','ANNUAL_WEIGHT_R2','STRATA','PSU',
        'PEOPLE_HELP_Y1','CLOSE_TO_Y1','LONELY_Y1','LONELY_Y2','MENTAL_HEALTH_Y1',
        'AGE_Y1','GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1','CONTENT_Y1','SAT_RELATNSHP_Y1')
if(requireNamespace('data.table',quietly=TRUE)) {
 dat<-as.data.frame(data.table::fread(source_file,select=vars,na.strings=c('','NA'),showProgress=FALSE))
} else {
 dat0<-utils::read.csv(source_file,check.names=FALSE,strip.white=TRUE,na.strings=c('','NA'),stringsAsFactors=FALSE)
 dat<-dat0[,vars,drop=FALSE];rm(dat0)
}
for(v in setdiff(vars,c('STRATA','PSU')))dat[[v]]<-suppressWarnings(as.numeric(as.character(dat[[v]])))
keep<-with(dat, PEOPLE_HELP_Y1 >=0 & PEOPLE_HELP_Y1 <=10 &
 CLOSE_TO_Y1 %in% c(1,2) & LONELY_Y1>=0 & LONELY_Y1<=10 &
 LONELY_Y2>=0 & LONELY_Y2<=10 & MENTAL_HEALTH_Y1>=0 & MENTAL_HEALTH_Y1<=10 &
 AGE_Y1>=18 & AGE_Y1<=99 & GENDER %in% c(1,2,3) &
 EDUCATION_3_Y1 %in% c(1,2,3) & INCOME_FEELINGS_Y1 %in% c(1,2,3,4) &
 CONTENT_Y1>=0 & CONTENT_Y1<=10 & SAT_RELATNSHP_Y1>=0 & SAT_RELATNSHP_Y1<=10 &
 WAVE_Y2==2 & ANNUAL_WEIGHT_L2>0 & ANNUAL_WEIGHT_R2>0 & !is.na(STRATA) & !is.na(PSU))
keep[is.na(keep)]<-FALSE
D<-dat[keep,,drop=FALSE]
if(nrow(D)!=125754L || length(unique(D$COUNTRY))!=23L) stop('Sample mismatch: count=',nrow(D),' populations=',length(unique(D$COUNTRY)))
names_cntry<-c('1'='Argentina','2'='Australia','3'='Brazil','4'='Egypt','5'='Germany',
 '6'='India','7'='Indonesia','8'='Israel','9'='Japan','10'='Kenya','11'='Mexico',
 '12'='Nigeria','13'='Philippines','14'='Poland','16'='South Africa','17'='Spain',
 '18'='Tanzania','19'='Turkiye','20'='United Kingdom','22'='United States',
 '23'='Sweden','24'='Hong Kong','25'='China')
D$help_c<-D$PEOPLE_HELP_Y1-5
D$no_close<-as.integer(D$CLOSE_TO_Y1==2)
D$interaction<-D$help_c*D$no_close
D$age10<-(D$AGE_Y1-45)/10
D$age10_sq<-D$age10^2
res<-list();checks<-list()
for(cid in sort(unique(D$COUNTRY))) {
 g<-D[D$COUNTRY==cid,,drop=FALSE]
 for(factor_var in c('GENDER','EDUCATION_3_Y1','INCOME_FEELINGS_Y1'))g[[factor_var]]<-factor(g[[factor_var]])
 des<-survey::svydesign(id=~PSU,strata=~STRATA,weights=~ANNUAL_WEIGHT_L2,data=g,nest=TRUE)
 fit<-survey::svyglm(LONELY_Y2 ~ LONELY_Y1 + MENTAL_HEALTH_Y1 + age10 + age10_sq +
     CONTENT_Y1 + SAT_RELATNSHP_Y1 + help_c + no_close + interaction +
     GENDER + EDUCATION_3_Y1 + INCOME_FEELINGS_Y1,design=des,family=stats::gaussian())
 b<-unname(coef(fit)['interaction']);s<-sqrt(unname(vcov(fit)['interaction','interaction']))
 if(!is.finite(b) || !is.finite(s) || s<=0) stop('Invalid interaction beta or SE for ',cid)
 res[[length(res)+1L]]<-data.frame(country=unname(names_cntry[as.character(cid)]),country_code=cid,
    n=nrow(g),term='help_c:no_close',beta_original=b,SE_survey=s,beta_severity=-b,stringsAsFactors=FALSE)
 checks[[length(checks)+1L]]<-data.frame(country_code=cid,n=nrow(g),design_df=survey::degf(des),
     nstrata=length(unique(g$STRATA)),npsu=nrow(unique(g[,c('STRATA','PSU')])))
 message(sprintf('M3 R %-19s n=%5d interaction_severity=%+.6f SE=%.6f',unname(names_cntry[as.character(cid)]),nrow(g),-b,s))
}
R<-do.call(rbind,res);C<-do.call(rbind,checks)
utils::write.csv(R,file.path(outdir,'M3_R_survey_by_country.csv'),row.names=FALSE)
utils::write.csv(C,file.path(outdir,'M3_R_design_check.csv'),row.names=FALSE)
if(nrow(R)!=23L || sum(C$n)!=125754L) stop('Incorrect R output structure')
PY<-utils::read.csv(python_country_file,check.names=FALSE,stringsAsFactors=FALSE)
comp<-merge(R,PY[,c('country','term','country_code','n','beta_original','SE_taylor_python')],
            by=c('country','term','country_code','n'),all=TRUE,suffixes=c('_R','_Python'))
if(nrow(comp)!=23L || anyNA(comp)) stop('R vs Python data matching incomplete')
comp$abs_diff_beta<-abs(comp$beta_original_R-comp$beta_original_Python)
comp$abs_diff_se<-abs(comp$SE_survey-comp$SE_taylor_python)
utils::write.csv(comp,file.path(outdir,'M3_R_Python_country_comparison.csv'),row.names=FALSE)
if(max(comp$abs_diff_beta)>1e-6 || max(comp$abs_diff_se)>1e-5)stop('R vs Python M3 mismatch')

meta_pm_mhk<-function(beta,se) {
 k<-length(beta);v<-se^2
 qm<-function(tau){w<-1/(v+tau);mu<-sum(w*beta)/sum(w);sum(w*(beta-mu)^2)}
 if(qm(0)<=k-1)tau<-0 else {
  top<-.01
  while(qm(top)>k-1){top<-top*2;if(top>1e7) stop('root failure')}
  tau<-stats::uniroot(function(x)qm(x)-(k-1),c(0,top),tol=1e-12)$root
 }
 w<-1/(v+tau);mu<-sum(w*beta)/sum(w)
 qr<-sum(w*(beta-mu)^2);sehk<-sqrt(max(1,qr/(k-1))/sum(w))
 tcrit<-stats::qt(.975,k-1);fw<-1/v;fmu<-sum(fw*beta)/sum(fw)
 q0<-sum(fw*(beta-fmu)^2);i2<-if(q0>0)100*max(0,(q0-(k-1))/q0)else 0
 halfpi<-stats::qt(.975,k-2)*sqrt(tau+sehk^2)
 c(k=k,meta_beta_original=mu,se_modified_HK=sehk,
  CI_original_low=mu-tcrit*sehk,CI_original_high=mu+tcrit*sehk,
  tau2_PM=tau,I2_pct=i2,PI_original_low=mu-halfpi,PI_original_high=mu+halfpi)
}
me<-meta_pm_mhk(R$beta_original,R$SE_survey)
M<-data.frame(term='help_c:no_close',as.list(me),
 beta_severity=-unname(me['meta_beta_original']),CI_severity_low=-unname(me['CI_original_high']),
 CI_severity_high=-unname(me['CI_original_low']),stringsAsFactors=FALSE)
utils::write.csv(M,file.path(outdir,'M3_R_survey_meta.csv'),row.names=FALSE)
if(!is.na(python_meta_file)) {
 Mpy<-utils::read.csv(python_meta_file,check.names=FALSE)
 for(pair in list(c('meta_beta_original','beta_original'),c('se_modified_HK','se_modified_HK'),
  c('tau2_PM','tau2_PM'),c('I2_pct','I2_pct'),
  c('CI_original_low','CI_original_low'),c('CI_original_high','CI_original_high'),
  c('PI_original_low','PI_original_low'),c('PI_original_high','PI_original_high'))){
  a<-as.numeric(M[[pair[1]]]);b<-as.numeric(Mpy[[pair[2]]]);
  if(abs(a-b)>1e-5)stop('Meta mismatch for ',pair[1],': ',a,' vs ',b)
 }
}
message(sprintf('M3 R/Python PASS. max delta beta=%.4g; max delta SE=%.4g',
 max(comp$abs_diff_beta),max(comp$abs_diff_se)))
