#!/usr/bin/env python3
"""P6 Stage 04: fixed baseline BMI (retrospective height policy G), causal biomarkers, GCS v2, SOFA proxies and QC.
Integrated Stages 02 and 03 are required, with their original hashes. The four
scientific sub-stages retain isolated namespaces and legacy output contracts.
Patient-level artifacts and private_review must remain on the secure server.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, io, json, math, os, re, shutil, tempfile, traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd



# ===== Fixed baseline BMI: audited policy G (retrospective height only) =====
BMI_POLICY = 'G_late_store_early_observation'
BMI_POLICY_DESCRIPTION = ('One fixed BMI per stay. MIMIC weight available by 3h; height priority: chart available by 3h, strictly prior OMR date, then observation by 3h with known late storetime. No later observation or later weight. eICU admission fields unchanged. Retrospective height is not guaranteed available at prediction time.')

def _baseline_bmi_namespace():
    ID='p6_stay_id'; PID='p6_patient_id'; F='feature_name'; V='value'
    OBS='p6_event_offset_minutes'; AV='p6_available_offset_minutes'
    HOURS=(0,1,2,3,6,12,24)
    NATIVE={'226512':'kg','226531':'lb','226730':'cm','226707':'in'}
    FACTORS={'kg':1.,'kgs':1.,'lb':.45359237,'lbs':.45359237,'lbs.':.45359237,'pounds':.45359237,'cm':1.,'in':2.54,'inch':2.54,'inches':2.54}
    COLS=[ID,F,V,OBS,AV]
    HEIGHT_COLS=[ID,OBS,AV,'height_cm']
    HEIGHT_FACTORS={'height (inches)':2.54,'height (cm)':1.0}

    def require(ok, msg):
        if not bool(ok):
            raise ValueError(msg)

    def signature(path):
        s = path.stat()
        return {'path': str(path.resolve()), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}

    def scan_baseline(ref,c,source,chunksize):
        """Same IDs, conversion and plausibility as 04a; extend the clock only.
        For positive availability times, require valid observation interval and
        availability no later than its end. At t<=0 preserve the original rule.
        """
        lookup=c[[ID,'subject_id','hadm_id','_admit','admittime','_eligible_end']].copy()
        lookup['hospital_start']=ref.dates(lookup.admittime)
        keys=['subject_id','hadm_id']; fields=keys+['stay_id','itemid','charttime','storetime','valuenum','valueuom']
        parts=[]; counts=dict(raw_rows=0,anthropometry_cohort_rows=0,valid_measurements=0,missing_storetime=0,valid_by_24h=0)
        for i,b in enumerate(ref.batches(source,chunksize,fields),1):
            counts['raw_rows']+=len(b)
            x=b[b.itemid.isin(NATIVE)&b.subject_id.isin(lookup.subject_id)].merge(lookup,on=keys,validate='many_to_one')
            if len(x):
                ob,st=ref.dates(x.charttime),ref.dates(x.storetime)
                keep=ob.ge(x.hospital_start)&ob.le(x._admit+pd.Timedelta(hours=max(HOURS)))&(x.stay_id.isna()|x.stay_id.eq(x[ID]))
                x=x.loc[keep].copy(); counts['anthropometry_cohort_rows']+=len(x)
                if len(x):
                    unit=x.valueuom.str.strip().str.lower().replace('',pd.NA).fillna(x.itemid.map(NATIVE))
                    weight=x.itemid.isin(['226512','226531']);x[F]=np.where(weight,'weight','height')
                    x[V]=ref.num(x.valuenum)*unit.map(FACTORS)
                    valid=(weight&unit.isin(['kg','kgs','lb','lbs','lbs.','pounds'])&x[V].between(2,500))|(~weight&unit.isin(['cm','in','inch','inches'])&x[V].between(100,250))
                    x[OBS]=(ob.loc[x.index]-x._admit).dt.total_seconds()/60
                    x[AV]=np.maximum(x[OBS],(st.loc[x.index]-x._admit).dt.total_seconds()/60)
                    counts['valid_measurements']+=int(valid.sum());counts['missing_storetime']+=int((valid&x[AV].isna()).sum())
                    ready=valid&x[AV].notna()&x[AV].le(max(HOURS)*60)&(x[AV].le(0)|x[AV].le(x._eligible_end))
                    counts['valid_by_24h']+=int(ready.sum());parts.append(x.loc[ready,COLS])
            if i%100==0: print(f'chartevents: {counts["raw_rows"]:,} rows scanned',flush=True)
        return (pd.concat(parts,ignore_index=True).drop_duplicates() if parts else pd.DataFrame(columns=COLS)),counts

    def select(rows,h):
        """Exact 04a latest-observation selection at each fixed cutoff, not a
        cumulative model feature. Contradictions at chosen time remain missing.
        """
        x=rows[rows[AV].le(h*60)].copy()
        if x.empty:return pd.DataFrame(columns=COLS),set(),set()
        x=x[x[OBS].eq(x.groupby([ID,F])[OBS].transform('max'))]
        q=x.groupby([ID,F,OBS])[V].agg(['min','max','median']).join(x.groupby([ID,F,OBS])[AV].max()).reset_index()
        good=q['max'].sub(q['min']).le(q[F].map({'weight':1.,'height':2.}))
        return q.loc[good].rename(columns={'median':V})[COLS],set(q.loc[~good&q[F].eq('height'),ID]),set(q.loc[~good&q[F].eq('weight'),ID])

    def scan_omr(ref, cohort, path, chunksize):
        """Strictly earlier calendar date than ICU admission, not hospital admission.
        OMR has no independent storetime. Date is recorded-date proxy only.
        """
        lookup = cohort[[ID, 'subject_id', '_admit']].copy()
        require(lookup.subject_id.is_unique, 'Expected one index ICU stay per subject')
        lookup['icu_date'] = lookup._admit.dt.normalize()
        require(lookup.icu_date.notna().all(), 'Missing ICU admission date')
        parts, inventories = [], []
        counts = dict(raw_rows=0, cohort_height_rows=0, explicit_unit_rows=0,
                      invalid_date_rows=0, same_day_rows=0, future_date_rows=0,
                      invalid_height_rows=0, valid_prior_height_rows=0)
        fields = ['subject_id', 'chartdate', 'seq_num', 'result_name', 'result_value']
        for b in ref.batches(path, chunksize, fields):
            counts['raw_rows'] += len(b)
            z = b[b.subject_id.isin(lookup.subject_id)].copy()
            z['label'] = z.result_name.str.strip().str.lower()
            z = z[z.label.str.contains(r'height|stature|body length',regex=True,na=False)].merge(lookup, on='subject_id', validate='many_to_one')
            if z.empty:
                continue
            counts['cohort_height_rows'] += len(z)
            z['date'] = pd.to_datetime(z.chartdate, format='%Y-%m-%d', errors='coerce')
            z['days_before_icu'] = (z.icu_date-z.date).dt.days
            z['height_cm'] = ref.num(z.result_value)*z.label.map(HEIGHT_FACTORS)
            explicit = z.label.isin(HEIGHT_FACTORS)
            plausible = z.height_cm.between(100, 250)
            prior = z.days_before_icu.gt(0)
            ready = explicit & plausible & prior
            counts['explicit_unit_rows'] += int(explicit.sum())
            counts['invalid_date_rows'] += int((explicit & z.date.isna()).sum())
            counts['same_day_rows'] += int((explicit & z.days_before_icu.eq(0)).sum())
            counts['future_date_rows'] += int((explicit & z.days_before_icu.lt(0)).sum())
            counts['invalid_height_rows'] += int((explicit & ~plausible).sum())
            counts['valid_prior_height_rows'] += int(ready.sum())
            z['valid_prior'] = ready
            inventories.append(z.groupby('label',dropna=False).agg(rows=(ID,'size'),valid_prior_rows=('valid_prior','sum')).reset_index())
            parts.append(z.loc[ready, [ID,'date','days_before_icu','height_cm']])
        columns = [ID,'date','days_before_icu','height_cm']
        rows = pd.concat(parts,ignore_index=True).drop_duplicates() if parts else pd.DataFrame(columns=columns)
        inventory = (pd.concat(inventories,ignore_index=True).groupby('label',dropna=False)[['rows','valid_prior_rows']].sum().reset_index()
                     if inventories else pd.DataFrame(columns=['label','rows','valid_prior_rows']))
        return rows, inventory, counts

    def select_omr(rows, days):
        """Latest eligible date; median distinct values when spread <=2 cm.
        Conflicting latest date remains missing, without older-date fallback.
        """
        x = rows if days is None else rows[rows.days_before_icu.le(days)]
        if x.empty:
            return pd.DataFrame(columns=[ID,'omr_height','omr_days']), set()
        x = x[x.date.eq(x.groupby(ID).date.transform('max'))]
        q = x.groupby(ID).agg(lo=('height_cm','min'),hi=('height_cm','max'),
                               omr_height=('height_cm','median'),omr_days=('days_before_icu','first')).reset_index()
        good = q.hi.sub(q.lo).le(2.0)
        return q.loc[good,[ID,'omr_height','omr_days']], set(q.loc[~good,ID])

    def combine(chart, hist, lo, hi, conflicts):
        """Keep chart height if present; never substitute OMR for chart weight.
        No OMR fallback for an explicitly contradictory chart height.
        OMR clock is date only: do not fabricate an observation/store timestamp.
        """
        x = chart.merge(hist,on=ID,how='left',validate='one_to_one')
        x['omr_height'] = pd.to_numeric(x.omr_height,errors='coerce').astype(float)
        x['omr_days'] = pd.to_numeric(x.omr_days,errors='coerce').astype(float)
        x['chart_height'] = x.height
        x['omr_used'] = x.height.isna() & x.omr_height.notna() & ~x[ID].isin(conflicts)
        x.loc[x.omr_used,'height'] = x.loc[x.omr_used,'omr_height']
        # The historic date is preserved separately; never assert exact clock.
        raw = x.weight/(x.height/100.)**2
        x['quarantined'] = raw.notna() & ~raw.between(lo,hi)
        x['BMI_admission'] = raw.where(raw.between(lo,hi))
        return x

    def scan(ref,cohort,path,size):
        """Retain the exact previous <=24h baseline scan while collecting all
        plausible heights observed within the index observation interval.
        Known storetime is required but its upper bound is deliberately relaxed
        for height only, even when stored after the observation end.
        """
        lookup=cohort[[ID,'subject_id','hadm_id','admittime','_admit','_eligible_end']].copy()
        lookup['hospital_start']=ref.dates(lookup.admittime)
        require(lookup.subject_id.is_unique,'Index subject IDs not unique')
        parts=[]; counts=dict(height_rows=0,valid_observed_in_index_interval=0,
                              valid_known_storetime=0,missing_storetime=0,
                              stored_after_observation_end=0)
        class Proxy:
            def __getattr__(self,k): return getattr(ref,k)
            def batches(self,path,size,names=None):
                for frame in ref.batches(path,size,names):
                    x=frame[frame.itemid.isin(['226730','226707']) & frame.subject_id.isin(lookup.subject_id)].merge(lookup,on=['subject_id','hadm_id'],validate='many_to_one')
                    if len(x):
                        ob=ref.dates(x.charttime); st=ref.dates(x.storetime)
                        x[OBS]=(ob-x._admit).dt.total_seconds()/60
                        x[AV]=np.maximum(x[OBS],(st-x._admit).dt.total_seconds()/60)
                        unit=x.valueuom.str.strip().str.lower().replace('',pd.NA).fillna(x.itemid.map({'226730':'cm','226707':'in'}))
                        x['height_cm']=ref.num(x.valuenum)*unit.map({'cm':1.,'in':2.54,'inch':2.54,'inches':2.54})
                        same=x.stay_id.eq(x[ID]).fillna(False)|x.stay_id.isna()
                        valid=same & ob.ge(x.hospital_start) & x[OBS].le(x._eligible_end) & x.height_cm.between(100,250)
                        ready=valid & x[AV].notna()
                        counts['height_rows']+=len(x)
                        counts['valid_observed_in_index_interval']+=int(valid.sum())
                        counts['valid_known_storetime']+=int(ready.sum())
                        counts['missing_storetime']+=int((valid & x[AV].isna()).sum())
                        counts['stored_after_observation_end']+=int((ready & x[AV].gt(x._eligible_end)).sum())
                        parts.append(x.loc[ready,HEIGHT_COLS])
                    yield frame
        baseline,basecounts=scan_baseline(Proxy(),cohort,path,size)
        heights=pd.concat(parts,ignore_index=True).drop_duplicates() if parts else pd.DataFrame(columns=HEIGHT_COLS)
        return baseline,basecounts,heights,counts

    def select_height(rows,early):
        """For late-recorded early heights choose latest observation <=3h.
        For later-observed heights choose earliest observation >3h.
        Exact duplicates removed; same-time spread >2cm withheld.
        No selection on BMI, outcomes or future weight.
        """
        x=rows.loc[(rows[OBS].le(180)&rows[AV].gt(180)) if early else rows[OBS].gt(180)].copy()
        if x.empty:return pd.DataFrame({ID:pd.Series(dtype='string'),'candidate_height':pd.Series(dtype=float),'candidate_obs':pd.Series(dtype=float),'candidate_av':pd.Series(dtype=float)}),set()
        x=x[x[OBS].eq(x.groupby(ID)[OBS].transform('max' if early else 'min'))]
        # Match baseline median semantics: unique value/observation/availability rows.
        q=x.groupby(ID).agg(lo=('height_cm','min'),hi=('height_cm','max'),candidate_height=('height_cm','median'),candidate_obs=(OBS,'first'),candidate_av=(AV,'max')).reset_index()
        good=q.hi.sub(q.lo).le(2)
        return q.loc[good,[ID,'candidate_height','candidate_obs','candidate_av']],set(q.loc[~good,ID])

    def fallback(x,candidate,blocked,label,lo,hi):
        """Fill only absent height; preserve chart/OMR values and weight."""
        z=x.merge(candidate,on=ID,how='left',validate='one_to_one')
        use=z.height.isna() & z.candidate_height.notna() & ~z[ID].isin(blocked)
        z.loc[use,'height']=z.loc[use,'candidate_height']
        z.loc[use,'height_observed']=z.loc[use,'candidate_obs']
        z.loc[use,'height_available']=z.loc[use,'candidate_av']
        z.loc[use,'height_source']=label
        raw=z.weight/(z.height/100)**2
        z['quarantined']=raw.notna()&~raw.between(lo,hi)
        z['BMI_admission']=raw.where(raw.between(lo,hi))
        return z.drop(columns=['candidate_height','candidate_obs','candidate_av'])

    def build(ref,a,db,c,base,admission_bmi):
        """Replicate policy G from the audited retrospective analysis, not H.
        Raw BMI retained until 04d screening. Legacy file/column names retained.
        OMR has a date only; never invent minute-level clocks.
        """
        cohort=c.reset_index()
        metadata={'policy':BMI_POLICY,'database':db,'weight_cutoff_hours':3 if db=='mimic' else 0}
        if db=='mimic':
            chart_path=ref.locate(a.mimic_root/'icu','chartevents')
            omr_path=ref.locate(a.mimic_root/'hosp','omr')
            cs,osig=signature(chart_path),signature(omr_path)
            omr,inventory,ocount=scan_omr(ref,cohort,omr_path,a.chunksize)
            oh,omr_conflict=select_omr(omr,None)
            chart,basecounts,heights,hcount=scan(ref,cohort,chart_path,a.chunksize)
            require(signature(chart_path)==cs and signature(omr_path)==osig,'BMI raw source changed during scan')
            ms,ch,cw=select(chart,3)
            z=admission_bmi(base,ms)
            causal=combine(z,oh,a.bmi_min,a.bmi_max,ch)
            causal['height_source']=np.select([causal.chart_height.notna(),causal.omr_used],['chart_by_3h','prior_omr'],default='missing')
            late,lc=select_height(heights,True)
            final=fallback(causal,late,ch|omr_conflict,'early_chart_late_store',a.bmi_min,a.bmi_max)
            require(final.weight.equals(causal.weight) and final.weight_available.equals(causal.weight_available),'BMI weight changed')
            require(final.loc[causal.height.notna(),'height'].equals(causal.loc[causal.height.notna(),'height']),'Existing height replaced')
            final['BMI_causal_reference']=causal.BMI_admission
            final['omr_height_date']=(final[ID].map(c._admit).dt.normalize()-pd.to_timedelta(final.omr_days.where(final.omr_used),unit='D')).dt.strftime('%Y-%m-%d').astype('string')
            final['omr_days']=final.omr_days.where(final.omr_used)
            metadata.update(chartevents=cs,omr=osig,baseline_scan_counts=basecounts,height_scan_counts=hcount,omr_scan_counts=ocount,chart_height_conflicts=len(ch),chart_weight_conflicts=len(cw),late_height_conflicts=len(lc),omr_conflicts=len(omr_conflict))
        else:
            final=admission_bmi(base,None)
            final['height_source']=np.where(final.height.notna(),'eicu_admission','missing')
            final['omr_height_date']=pd.Series(pd.NA,index=final.index,dtype='string')
            final['omr_days']=np.nan
            final['BMI_causal_reference']=final.BMI_admission.where(final.BMI_admission.between(a.bmi_min,a.bmi_max))
        final['height_source']=final.height_source.astype('string')
        final['height_retrospective']=final.height_source.eq('early_chart_late_store').astype(bool)
        final['weight_source']=pd.Series(np.where(final.weight.notna(),'chart_by_3h' if db=='mimic' else 'eicu_admission','missing'),index=final.index,dtype='string')
        # The original 04d stage owns quarantine and final value screening.
        final['BMI_admission']=final.weight/(final.height/100.)**2
        cols=[ID,PID,'height','weight','height_observed','height_available','weight_observed','weight_available','BMI_admission','BMI_causal_reference','height_source','weight_source','height_retrospective','omr_height_date','omr_days']
        return final[cols],metadata

    return SimpleNamespace(**{k:v for k,v in locals().items() if not k.startswith('_')})

BASELINE_BMI = _baseline_bmi_namespace()

# ===== 04a: 04a_compute_p6_biomarkers(1).py =====
def _stage04a_namespace():
    ID='p6_stay_id'; PID='p6_patient_id'; OBS='p6_event_offset_minutes'; AV='p6_available_offset_minutes'
    END='valid_until_minutes'; F='feature_name'; V='value'; SRC='source_table'; UNIT='target_unit'; SPEC='specimen_id'
    HOURS=list(range(3,49,3)); DBS=('mimic','eicu')
    UNITS={'WBC':'K/uL','ANC_direct':'K/uL','ALC_direct':'K/uL','Neutrophils_pct':'%','Lymphocytes_pct':'%',
           'Platelets':'K/uL','RDW':'%','Albumin':'g/dL','Height':'cm','Weight':'kg',
           'NIBP_SBP':'mmHg','NIBP_DBP':'mmHg','ART_SBP':'mmHg','ART_DBP':'mmHg'}
    DERIVED={'ANC':'K/uL','ALC':'K/uL','NLR':'ratio','PLR':'ratio','RAR':'%/(g/dL)',
             'PP_NIBP':'mmHg','PP_ART':'mmHg','ePWV_NIBP':'m/s','ePWV_ART':'m/s'}
    COLS=[ID,PID,F,V,UNIT,SRC,SPEC,OBS,AV,END,'dedup_status','active_at_any_landmark']
    OUT=[ID,PID,'landmark_hours',F,UNIT,V,OBS,AV,'method','component_a','component_a_value','component_a_time','component_a_available','component_b','component_b_value','component_b_time','component_b_available','age_used','sample_key','source_pair']

    def check(ok,msg):
        if not ok: raise ValueError(msg)

    def sha(p):
        h=hashlib.sha256()
        with open(p,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()

    def readj(p): return json.loads(p.read_text())
    def mod(p,n):
        s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

    def load(p,cols,size):
        """No string round-trip for numeric clocks stored in Parquet."""
        if p.suffix=='.parquet':
            import pyarrow.parquet as pq
            pf=pq.ParquetFile(p); check(set(cols)<=set(pf.schema_arrow.names),f'Missing columns: {p}')
            yield from (b.to_pandas() for b in pf.iter_batches(columns=cols,batch_size=size))
        else:
            text=[ID,PID,F,UNIT,SRC,SPEC,'dedup_status','Gender','Ethnicity']
            yield from pd.read_csv(p,usecols=cols,dtype={c:'string' for c in cols if c in text},chunksize=size,float_precision='round_trip')

    def read(p,cols,size): return pd.concat(list(load(p,cols,size)),ignore_index=True)
    def active(g,t): return g[AV].le(t)&g[OBS].le(t)&(g[END].isna()|g[END].gt(t))

    def epwv(age,sbp,dbp):
        """Zhao et al. PLOS ONE 2025, doi:10.1371/journal.pone.0328818.
        Use the printed coefficient 0.004561 (not 0.004560 in other studies).
        """
        mbp=dbp+0.4*(sbp-dbp)
        return 9.587-0.402*age+0.004561*age**2-0.00002621*age**2*mbp+0.003176*age*mbp-0.01832*mbp

    def unique_values(g,keys,features):
        """Collapse exact copies; reject conflicting values within a sample/key.
        Availability of an identical value is its first recorded availability.
        """
        a=g[g[F].isin(features)]
        q=a.groupby(keys+[F],sort=False,dropna=False).agg(n=(V,'nunique'),val=(V,'first'),clock=(AV,'min')).reset_index()
        q=q[q.n.eq(1)]
        if q.empty:
            return g[keys].iloc[:0].assign(**{x+y:pd.Series(dtype='float64') for x in features for y in ('','_av')})
        p=q.pivot(index=keys,columns=F,values=['val','clock']); p.columns=[f+('_av' if k=='clock' else '') for k,f in p.columns]; p=p.reset_index()
        for f in features:
            for c in (f,f+'_av'):
                if c not in p:p[c]=np.nan
        return p

    def emit(p,f,value,method,a,b=None,age=None,sample=None,source=None):
        """One observation per valid anchor, with effective component clocks."""
        if len(p)==0:return pd.DataFrame(columns=OUT)
        # Components are named tuples (name, value, observation clock, availability).
        r=pd.DataFrame({ID:p[ID],F:f,UNIT:DERIVED[f],V:value,'method':method,
                        'component_a':a[0],'component_a_value':a[1],'component_a_time':a[2],'component_a_available':a[3]})
        if b is None:b=('',np.nan,np.nan,np.nan)
        for k,x in zip(['component_b','component_b_value','component_b_time','component_b_available'],b):r[k]=x
        r[OBS]=r[['component_a_time','component_b_time']].max(axis=1)
        r[AV]=r[['component_a_available','component_b_available']].max(axis=1)
        r['age_used']=np.nan if age is None else age
        r['sample_key']='' if sample is None else sample
        r['source_pair']='' if source is None else source
        return r[np.isfinite(r[V])&r[V].ge(0)].copy()

    def comp(p,f):return (f,p[f],p[OBS],p[f+'_av'])

    def blood(g,db):
        """Same native specimen + exact time in MIMIC; lab time proxy in eICU.
        Chart direct counts can be retained as standalone observations, and paired
        only with other direct counts at the same chart timestamp (proxy). No
        cross-source/sample mixing for CBC-derived ratios.
        """
        fs=['WBC','Neutrophils_pct','Lymphocytes_pct','ANC_direct','ALC_direct','Platelets']
        lab=g[g[SRC].eq('labevents' if db=='mimic' else 'lab')].copy()
        if db=='mimic':lab=lab[lab[SPEC].ne('')]
        keys=[ID,OBS,SRC,SPEC] if db=='mimic' else [ID,OBS,SRC]
        p=unique_values(lab,keys,fs)
        if SPEC not in p:p[SPEC]=''
        # Never infer a direct count's value from an incompatible specimen.
        for count,pct in [('ANC','Neutrophils_pct'),('ALC','Lymphocytes_pct')]:
            direct=p[count+'_direct']; calculated=(p.WBC*p[pct]/100).where(p.WBC.gt(0)&p[pct].between(0,100))
            p[count]=direct.combine_first(calculated); p[count+'_method']=np.where(direct.notna(),'direct','WBC_times_percent')
            p[count+'_av']=p[count+'_direct_av'].where(direct.notna(),p[['WBC_av',pct+'_av']].max(axis=1))
        if db=='mimic':
            chart=g[g[SRC].eq('chartevents')&g[F].isin(['ANC_direct','ALC_direct'])&g.dedup_status.ne('ambiguous_lab_overlap')]
            ch=unique_values(chart,[ID,OBS,SRC],['ANC_direct','ALC_direct']); ch[SPEC]=''
            # If a laboratory count is available at the same time, do not add a
            # second chart-only count. This also prevents mixing across sources.
            for f in ('ANC','ALC'):
                ch[f]=ch[f+'_direct']; ch[f+'_av']=ch[f+'_direct_av']; ch[f+'_method']='direct_chart_time_proxy'
                known=p.loc[p[f].notna(),[ID,OBS]].drop_duplicates().assign(_lab=True)
                ch=ch.merge(known,on=[ID,OBS],how='left'); ch.loc[ch._lab.eq(True),[f,f+'_av']]=np.nan; ch=ch.drop(columns='_lab')
            ch['Platelets']=np.nan; ch['Platelets_av']=np.nan
            p=pd.concat([p,ch],ignore_index=True) if len(ch) else p
        output=[]
        for f,pct in [('ANC','Neutrophils_pct'),('ALC','Lymphocytes_pct')]:
            d=p[p[f].notna()&p[f+'_method'].ne('WBC_times_percent')]; z=p[p[f].notna()&p[f+'_method'].eq('WBC_times_percent')]
            output.append(emit(d,f,d[f],d[f+'_method'],(f+'_direct',d[f],d[OBS],d[f+'_av']),sample=d[SPEC],source=d[SRC]))
            output.append(emit(z,f,z[f],z[f+'_method'],comp(z,'WBC'),comp(z,pct),sample=z[SPEC],source=z[SRC]))
        for f,num,den in [('NLR','ANC','ALC'),('PLR','Platelets','ALC')]:
            z=p[p[num].notna()&p[den].gt(0)]
            method=(z[SRC].map({'labevents':'same_specimen','lab':'lab_time_proxy','chartevents':'direct_chart_time_proxy'})+';ALC='+z.ALC_method)
            if f=='NLR':method=method+';ANC='+z.ANC_method
            output.append(emit(z,f,z[num]/z[den],method,comp(z,num),comp(z,den),sample=z[SPEC],source=z[SRC]))
        return output

    def time_series(g,f,db):
        """Use active lab values; MIMIC chart-only fallback when unambiguous.
        Conflicting values at the same time are ambiguous and excluded. Equal
        values at that time are one RAR anchor, even across different specimens.
        A later lab must not suppress a chart value in an earlier snapshot.
        """
        z=g[g[F].eq(f)&g[SRC].eq('labevents' if db=='mimic' else 'lab')]
        if db=='mimic':
            ch=g[g[F].eq(f)&g[SRC].eq('chartevents')&g.dedup_status.ne('ambiguous_lab_overlap')]
            if len(ch):
                known=z[[ID,OBS]].drop_duplicates().assign(_lab=True)
                ch=ch.merge(known,on=[ID,OBS],how='left');ch=ch[~ch._lab.eq(True)].drop(columns='_lab')
                z=pd.concat([z,ch],ignore_index=True)
        q=z.groupby([ID,OBS],sort=False).agg(n=(V,'nunique'),v=(V,'first'),clock=(AV,'min'),source=(SRC,'first')).reset_index()
        return q[q.n.eq(1)].drop(columns='n')

    def rar(g,db,tolerance):
        """Nearest albumin for each RDW, tie -> earlier sample; reuse permitted.
        Both components are already available at the current landmark. No future
        landmark is accessed. Pairings may change when a nearer result arrives.
        """
        r=time_series(g,'RDW',db); a=time_series(g,'Albumin',db); a=a[a.v.gt(0)]; r=r[r.v.gt(0)]
        if r.empty or a.empty:return pd.DataFrame(columns=OUT)
        r=r.rename(columns={'v':'rdw','clock':'rdw_av','source':'rdw_source'}).sort_values([OBS,ID]); a=a.rename(columns={OBS:'alb_time','v':'alb','clock':'alb_av','source':'alb_source'}).sort_values(['alb_time',ID])
        r[ID]=r[ID].astype(str); a[ID]=a[ID].astype(str)
        args=dict(left_on=OBS,right_on='alb_time',by=ID,tolerance=float(tolerance*60))
        lo=pd.merge_asof(r,a,direction='backward',**args); hi=pd.merge_asof(r,a,direction='forward',**args)
        use=lo.alb_time.isna()|((hi.alb_time-lo[OBS])<(lo[OBS]-lo.alb_time))
        for f in ('alb_time','alb','alb_av','alb_source'):lo[f]=lo[f].where(~use,hi[f])
        z=lo[lo.alb.notna()]
        return emit(z,'RAR',z.rdw/z.alb,f'nearest_albumin_within_{tolerance:g}h',('RDW',z.rdw,z[OBS],z.rdw_av),('Albumin',z.alb,z.alb_time,z.alb_av),source=z.rdw_source+';'+z.alb_source)

    def mimic_admission_measurements(ref, cohort, source, chunksize):
        """Select the latest eligible measurement per component in the index admission."""
        lookup = cohort.reset_index()[[ID, 'subject_id', 'hadm_id', '_admit', 'admittime']]
        lookup['hospital_start'] = ref.dates(lookup['admittime'])
        keys = ['subject_id', 'hadm_id']
        fields = keys + ['stay_id', 'itemid', 'charttime', 'storetime', 'valuenum', 'valueuom']
        # Use admission-weight items only. Daily weights are time-varying predictors.
        native_units = {'226512': 'kg', '226531': 'lb', '226730': 'cm', '226707': 'in'}
        factors = {'kg': 1., 'kgs': 1., 'lb': .45359237, 'lbs': .45359237,
                   'lbs.': .45359237, 'pounds': .45359237, 'cm': 1.,
                   'in': 2.54, 'inch': 2.54, 'inches': 2.54}
        candidates = []
        for chunk in ref.batches(source, chunksize, fields):
            items = chunk[chunk.itemid.isin(native_units)]
            if items.empty:
                continue
            x = items.merge(lookup, on=keys, validate='many_to_one')
            observed, stored = ref.dates(x.charttime), ref.dates(x.storetime)
            known = (observed.ge(x.hospital_start) & observed.le(x._admit) &
                     stored.notna() & stored.le(x._admit) &
                     (x.stay_id.isna() | x.stay_id.eq(x[ID])))
            x = x.loc[known].copy()
            if x.empty:
                continue
            unit = x.valueuom.str.strip().str.lower().replace('', pd.NA).fillna(x.itemid.map(native_units))
            weight = x.itemid.isin(['226512', '226531'])
            x[F] = np.where(weight, 'weight', 'height')
            x[V] = ref.num(x.valuenum) * unit.map(factors)
            valid = ((weight & unit.isin(['kg','kgs','lb','lbs','lbs.','pounds']) & x[V].between(2,500)) |
                     (~weight & unit.isin(['cm','in','inch','inches']) & x[V].between(100,250)))
            x[OBS] = (observed.loc[x.index] - x._admit).dt.total_seconds() / 60
            x[AV] = np.maximum(x[OBS], (stored.loc[x.index] - x._admit).dt.total_seconds() / 60)
            candidates.append(x.loc[valid, [ID, F, V, OBS, AV]])
        columns = [ID, F, V, OBS, AV]
        if not candidates or not any(len(frame) for frame in candidates):
            return pd.DataFrame(columns=columns)
        rows = pd.concat(candidates, ignore_index=True).drop_duplicates()
        latest = rows.groupby([ID, F])[OBS].transform('max')
        rows = rows[rows[OBS].eq(latest)]
        grouped = rows.groupby([ID, F, OBS])[V].agg(['min','max','median'])
        available = rows.groupby([ID, F, OBS])[AV].max()
        grouped = grouped.join(available).reset_index()
        # Quarantine contradictory readings at the chosen time; allow unit rounding.
        tolerance = grouped[F].map({'weight': 1., 'height': 2.})
        grouped = grouped[grouped['max'].sub(grouped['min']).le(tolerance)]
        return grouped.rename(columns={'median': V})[columns]


    def admission_bmi(base, measurements=None):
        """One row per stay. Missing components leave BMI missing for the entire stay."""
        out = base[[ID, PID]].copy().set_index(ID)
        for component, field in [('height', 'Height_admission_cm'), ('weight', 'Weight_admission_kg')]:
            if measurements is None:
                value = base.set_index(ID)[field]
                moment = pd.Series(0., index=value.index).where(value.notna())
                out[component] = value
                out[component + '_observed'] = moment
                out[component + '_available'] = moment
            else:
                rows = measurements.loc[measurements[F].eq(component)].set_index(ID)
                for column, suffix in [(V, ''), (OBS, '_observed'), (AV, '_available')]:
                    out[component + suffix] = pd.to_numeric(rows[column], errors='raise').astype(float)
        out['BMI_admission'] = out.weight / (out.height / 100.) ** 2
        return out.reset_index()


    def pressure(g,base,kind):
        fs=[kind+'_SBP',kind+'_DBP']; p=unique_values(g,[ID,OBS,SRC],fs); s,d=fs
        p=p[p[s].gt(0)&p[d].gt(0)&p[s].ge(p[d])].copy()
        # Pair same source/time first. Identical pairs across sources count once;
        # conflicting paired values at the same time are not silently averaged.
        if p.empty:return []
        p['_pair_av']=p[[s+'_av',d+'_av']].max(axis=1); p=p.sort_values('_pair_av').drop_duplicates([ID,OBS,s,d]); p=p[~p.duplicated([ID,OBS],keep=False)]
        p=p.merge(base[[ID,'Age']],on=ID,how='left'); method='same_source_exact_time'
        return [emit(p,'PP_'+kind,p[s]-p[d],method,comp(p,s),comp(p,d),source=p[SRC]),
                emit(p,'ePWV_'+kind,epwv(p.Age,p[s],p[d]),method+';Zhao_2025',comp(p,s),comp(p,d),age=p.Age,source=p[SRC])]

    def snapshot(g,base,db,h,main_tol):
        out=blood(g,db)+pressure(g,base,'NIBP')+pressure(g,base,'ART')
        rr={n:rar(g,db,n) for n in (1,3,6)};out.append(rr[main_tol])
        nonempty=[x for x in out if len(x)]
        z=pd.concat(nonempty,ignore_index=True) if nonempty else pd.DataFrame(columns=OUT)
        z[PID]=z[ID].map(base.set_index(ID)[PID]);z['landmark_hours']=h
        check(z[PID].notna().all() and z[AV].le(h*60).all() and z[OBS].le(h*60).all(),'Derived event timing or cohort violation')
        # Uniform schema, including empty snapshots; no outcomes in derived events.
        for f in OUT:
            if f in (ID,PID,F,UNIT,'method','component_a','component_b','sample_key','source_pair'):z[f]=z[f].astype('string')
            elif f=='landmark_hours':z[f]=z[f].astype('int16')
            else:z[f]=pd.to_numeric(z[f],errors='raise').astype('float64')
        return z[OUT],rr

    def run_db(a,ref,stage,db,c,expected,elig):
        c=c.set_index(ID); path=ref.locate(a.input/db,'events_versioned'); parts=[]; total=0
        for b in load(path,COLS,a.chunksize):
            total+=len(b); b=b[b[F].isin(UNITS)].copy()
            if b.empty:continue
            for k in (ID,PID,SRC,SPEC,F,UNIT,'dedup_status'):b[k]=b[k].astype('string').fillna('')
            for k in (OBS,AV,END,V):b[k]=pd.to_numeric(b[k],errors='raise').astype(float)
            check(b[UNIT].eq(b[F].map(UNITS)).all(),'Unit mismatch')
            cut=b[ID].map(c._cutoff)
            ok=b[ID].map(c[PID]).eq(b[PID])&np.isfinite(b[V])&np.isfinite(b[OBS])&np.isfinite(b[AV])&b[AV].ge(b[OBS])&b[AV].le(cut)&(b[OBS].ge(0)|b[F].eq('Height'))
            check(ok.fillna(False).all(),db+': invalid component clocks/IDs')
            parts.append(b)
        check(total==int(expected.ledger_rows),db+': ledger row count mismatch')
        g=pd.concat(parts,ignore_index=True); del parts
        base=read(ref.locate(a.input/db,'baseline_candidates'),[ID,PID,'Age','Height_admission_cm','Weight_admission_kg'],a.chunksize)
        for f in (ID,PID):base[f]=base[f].astype('string')
        for f in ('Age','Height_admission_cm','Weight_admission_kg'):base[f]=pd.to_numeric(base[f],errors='raise').astype(float)
        check(not base[ID].duplicated().any() and set(base[ID])==set(c.index) and base[ID].map(c[PID]).eq(base[PID]).all(),'Baseline cohort mismatch')
        check(base.Age.between(0,90).all(),'Expected 03d age top-code')
        check(base.Height_admission_cm.dropna().between(100,250).all() and base.Weight_admission_kg.dropna().between(2,500).all(),'Invalid admission anthropometry')
        out=stage/db;out.mkdir(); coverage=[];sens=[];methods=[];rows=[]
        baseline, bmi_metadata = BASELINE_BMI.build(ref,a,db,c,base,admission_bmi)
        (out/'bmi_source_metadata.json').write_text(json.dumps(bmi_metadata,indent=2))
        baseline_path = ref.save(baseline, out/'bmi_admission', a.format)
        for h in HOURS:
            t=h*60; ids=c.index[c._eligible_end.gt(t)];den=len(ids)
            check(den==int(elig.loc[h]),f'{db} {h}h eligibility mismatch')
            x=g[active(g,t)&g[ID].isin(ids)]; b=base[base[ID].isin(ids)]
            z,rr=snapshot(x,b,db,h,a.rar_hours); ref.save(z,out/f'landmark_{h:02d}',a.format)
            rows.append(dict(database=db,landmark_hours=h,eligible_patients=den,derived_observations=len(z)))
            for f in DERIVED:
                y=z[z[F].eq(f)]; v=y[V]; n=y[ID].nunique()
                coverage.append(dict(database=db,landmark_hours=h,feature_name=f,eligible_patients=den,patients_available=n,coverage_pct=100*n/den if den else np.nan,observations=len(y),minimum=v.min(),median=v.median(),maximum=v.max(),mean=v.mean()))
            for n,r in rr.items():
                count=r[ID].nunique();gap=(r.component_a_time-r.component_b_time).abs() if len(r) else pd.Series(dtype=float)
                sens.append(dict(database=db,landmark_hours=h,tolerance_hours=n,primary=n==a.rar_hours,eligible_patients=den,patients_available=count,coverage_pct=100*count/den if den else np.nan,observations=len(r),median_gap_minutes=gap.median(),max_gap_minutes=gap.max()))
            for (f,m),y in z.groupby([F,'method']):methods.append(dict(database=db,landmark_hours=h,feature_name=f,method=m,observations=len(y),patients=y[ID].nunique()))
            print(f'{db} {h:02d}h: {den:,} eligible; {len(z):,} derived observations',flush=True)
        check(sum(r['eligible_patients'] for r in rows)==int(expected.expected_landmark_rows),'Total eligibility mismatch')
        return coverage,sens,methods,rows,(db,sha(baseline_path))


    def run(a, ref, harm, comm, rank, size):
        stage=None;setup=None
        if rank==0:
            try:
                a.output=a.output.resolve();check(not a.output.exists(),'Output already exists')
                m=readj(a.input/'03d_manifest.json');m2=readj(a.events/'02_manifest.json');ma=readj(a.audit/'02a_manifest.json');mb=readj(a.harmonized/'03b_manifest.json')
                check(m['complete'] and m2['complete'] and ma['complete'] and m['landmarks_hours']==HOURS and ma['landmarks_hours']==HOURS and m2['horizon_hours']==48,'Incompatible upstream stages')
                check(sha(a.finalize_script)==m['script_sha256'] and sha(a.extract_script)==m2['script_sha256'],'Script provenance mismatch')
                check(mb['complete'] and sha(a.harmonize_script)==mb['script_sha256'] and sha(a.harmonized/'03b_manifest.json')==m['upstream_manifest_sha256']['03b'],'03b provenance mismatch')
                check(sha(a.events/'02_manifest.json')==m['upstream_manifest_sha256']['02'] and sha(a.audit/'02a_manifest.json')==m['upstream_manifest_sha256']['02a'],'Manifest lineage mismatch')
                registry=pd.read_csv(a.input/'03d_feature_registry.csv');check(not registry[F].duplicated().any() and registry.original_common.sum()==74 and registry.common_point_mapping.sum()==93,'Expected 74/93 feature registry')
                check(registry.set_index(F).loc[list(UNITS),UNIT].to_dict()==UNITS,'Registry component units disagree')
                q=pd.read_csv(a.input/'03d_database_qc.csv').set_index('database');check(set(q.index)==set(DBS),'Database QC mismatch')
                el=pd.read_csv(a.audit/'02a_landmark_eligibility.csv');el=el[el.landmark_hours.isin(HOURS)]
                check(not el.duplicated(['database','landmark_hours']).any() and len(el)==32,'Landmark eligibility schema mismatch')
                a.output.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.04a_',dir=a.output.parent))
                # Reconstruct the exact stage 02 cutoff using the existing helper.
                # Only small admission tables are reread, not the raw event sources.
                with tempfile.TemporaryDirectory(dir=stage) as tmp:
                    tmp=Path(tmp);[(tmp/db).mkdir() for db in DBS]
                    aa=SimpleNamespace(input=a.events,cohorts=a.cohorts,mimic_root=a.mimic_root,eicu_root=a.eicu_root,chunksize=a.chunksize)
                    cohorts,_=harm.prepare_cohorts(ref,aa,m2,tmp)
                verify_stroke_metadata(a, ref, cohorts)
                for db in DBS:
                    for name in ('outcomes','demographics_raw'):
                        check(sha(ref.locate(a.input/db,name))==sha(ref.locate(a.events/db,name)),'Upstream baseline/outcome mismatch')
                shutil.copy2(a.input/'03d_feature_registry.csv',stage/'04a_upstream_feature_registry.csv')
                pd.DataFrame([dict(feature_name=f,target_unit=u,aggregation='min;median;mean;max',role='candidate_derived') for f,u in DERIVED.items()]).to_csv(stage/'04a_biomarker_registry.csv',index=False)
                setup=(None,stage,cohorts,q,el)
            except Exception:
                if stage:shutil.rmtree(stage,ignore_errors=True)
                setup=(traceback.format_exc(),None,None,None,None)
        if comm:setup=comm.bcast(setup,root=0)
        err,stage,cohorts,q,el=setup
        if err:raise RuntimeError(err)
        results=[];errors=[]
        for i,db in enumerate(DBS):
            if i%size!=rank:continue
            try:results.append(run_db(a,ref,stage,db,cohorts[db],q.loc[db],el[el.database.eq(db)].set_index('landmark_hours').eligible_strict_observation_bound))
            except Exception:errors.append(db+': '+traceback.format_exc())
        gathered=comm.gather((results,errors),root=0) if comm else [(results,errors)];err=None
        if rank==0:
            try:
                es=[e for _,errors in gathered for e in errors];check(not es,'\n'.join(es));rr=[r for results,_ in gathered for r in results];check(len(rr)==2,'Missing database')
                for i,name in enumerate(('coverage','rar_sensitivity','methods','landmark_qc')):pd.DataFrame([x for r in rr for x in r[i]]).to_csv(stage/f'04a_{name}.csv',index=False)
                manifest=dict(complete=True,stage='04a',script_sha256=sha(Path(__file__)),stage03d_manifest_sha256=sha(a.input/'03d_manifest.json'),stage02_manifest_sha256=sha(a.events/'02_manifest.json'),stage02a_manifest_sha256=sha(a.audit/'02a_manifest.json'),harmonize_script_sha256=sha(a.harmonize_script),input_registry_sha256=sha(a.input/'03d_feature_registry.csv'),input_ledger_sha256={db:sha(ref.locate(a.input/db,'events_versioned')) for db in DBS},mpi_ranks=size,landmarks_hours=HOURS,original_common=74,expanded_common=93,biomarkers=list(DERIVED),bmi_admission_sha256=dict(r[4] for r in rr),rar_primary_hours=a.rar_hours,rar_sensitivity_hours=[1,3,6],epwv_reference='10.1371/journal.pone.0328818',epwv_age_squared_coefficient=0.004561,notes=['Snapshots must be aggregated independently at stage 05; never concatenate landmark snapshots before aggregation.','Primary RAR uses nearest albumin per RDW among observations available at landmark; MIMIC lab preference with unambiguous chart-only fallback; earlier tie, reuse allowed; equal-time conflicting values excluded.','CBC pairs require exact same specimen and time in MIMIC lab, exact lab time proxy in eICU. Chart direct counts separate; no cross-source CBC pairing.','Fixed baseline BMI policy G; see bmi_policy_description. The retrospective height exception applies only to BMI; all dynamic feature timing rules unchanged. Age top-code inherited from 03d.','No imputation; no score computation; no outcome predictors; provisional mappings retained.'])
                manifest.update(bmi_policy=BMI_POLICY,bmi_policy_description=BMI_POLICY_DESCRIPTION,bmi_source_metadata_sha256={db:sha(stage/db/'bmi_source_metadata.json') for db in DBS});(stage/'04a_manifest.json').write_text(json.dumps(manifest,indent=2));check(not a.output.exists(),'Output already exists');stage.rename(a.output);print('Completed:',a.output,flush=True)
            except Exception:err=traceback.format_exc();shutil.rmtree(stage,ignore_errors=True)
        if comm:err=comm.bcast(err,root=0)
        if err:raise RuntimeError(err)

    return SimpleNamespace(**{k:v for k,v in locals().items() if not k.startswith("_")})

# ===== 04b: 04b_compute_p6_scores_v2(1).py =====
def _stage04b_namespace():
    ID='p6_stay_id'; PID='p6_patient_id'; OBS='p6_event_offset_minutes'; AV='p6_available_offset_minutes'
    END='valid_until_minutes'; INTEND='p6_interval_end_offset_minutes'; F='feature_name'; V='value'; UNIT='target_unit'; SRC='source_table'
    ART='arterial_confirmed_available_minutes'; HOURS=list(range(3,49,3)); DBS=('mimic','eicu')
    ORG=['respiration','coagulation','liver','cardiovascular','cns','renal']
    UNITS={'GCS_E':'score','GCS_M':'score','GCS_V':'score','GCS_total_direct':'score','RASS':'score','Platelets':'K/uL','Bilirubin_Total':'mg/dL','Creatinine':'mg/dL','ART_MAP':'mmHg','NIBP_MAP':'mmHg','pO2_blood':'mmHg','FiO2':'%'}
    COLS=[ID,PID,F,V,UNIT,SRC,OBS,AV,END,ART,'quality_flag','specimen_id','dedup_status']
    GCS=['GCS_E','GCS_M','GCS_V','GCS_total_direct']; GC_RANGE=dict(zip(GCS,[(1,4),(1,6),(1,5),(3,15)]))
    GOUT=[ID,PID,OBS,AV,'landmark_hours','GCS','method','sedation_review']
    # Explicit complete phrases only: no digit extraction from arbitrary text.
    TEXT={
     'GCS_E':{4:['spontaneous','spontaneously','eyes open spontaneously'],3:['to speech','to voice','to verbal command','opens eyes to voice'],2:['to pain','to painful stimuli','opens eyes to pain'],1:['none','no response','no eye opening']},
     'GCS_M':{6:['obeys commands','obeys','follows commands','obeys simple commands'],5:['localizes pain','localizes','localises pain','localizes to noxious stimuli'],4:['withdraws from pain','withdraws','withdrawal','normal flexion'],3:['abnormal flexion','flexion to pain','decorticate'],2:['extension to pain','abnormal extension','extension','decerebrate'],1:['none','no response','no motor response']},
     'GCS_V':{5:['oriented','orientated'],4:['confused','confused conversation'],3:['inappropriate words','inappropriate'],2:['incomprehensible sounds','incomprehensible','incomprehensible speech'],1:['none','no response','no verbal response']}}
    TEXT={f:{s:val for val,ss in d.items() for s in ss} for f,d in TEXT.items()}

    def check(ok,msg):
        if not ok: raise ValueError(msg)

    def sha(p):
        h=hashlib.sha256()
        with open(p,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()

    def mod(p,n):
        s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

    def j(p):return json.loads(p.read_text())
    def num(s):return pd.to_numeric(s,errors='coerce').astype(float)
    def read(ref,path,size,cols=None):
        """Preserve numeric clocks. CSV fallback also uses round-trip parsing."""
        cols=list(cols or ref.header(path)); names=ref.header(path); original=[names[c.lower()] for c in cols]; text={ID,PID,F,UNIT,SRC,'quality_flag','specimen_id','dedup_status','candidate_feature','candidate_unit','itemid','celllabel','cellpath','drugname','airwaytype','respchartvaluelabel','respchartvalue','statusdescription'}
        if path.suffix=='.parquet':
            import pyarrow.parquet as pq
            pf=pq.ParquetFile(path)
            batches=[]
            for b in pf.iter_batches(columns=original,batch_size=size):
                x=b.to_pandas();x=x.rename(columns=dict(zip(original,cols)));batches.append(x[cols])
            z=pd.concat(batches,ignore_index=True) if batches else pd.DataFrame(columns=cols)
        else:
            z=pd.read_csv(path,usecols=original,dtype={n:'string' for c,n in zip(cols,original) if c in text},float_precision='round_trip').rename(columns=dict(zip(original,cols)))[cols]
        for k in set(cols)&text:z[k]=z[k].astype('string').fillna('')
        return z

    def active(g,t):return g[AV].le(t)&g[OBS].le(t)&(g[END].isna()|g[END].gt(t))
    def window(g,t):
        lo=max(0,t-1440)
        return g[g[OBS].ge(0)&g[OBS].le(t)&(g[OBS].gt(lo) if lo else g[OBS].ge(lo))]

    def text_gcs(s,f):
        s=str(s).strip().lower(); s=re.sub(r'\s+',' ',s)
        if re.search(r'intubat|\bett\b|\btrach|unable|not test|sedat|\b1t\b',s):return np.nan,True
        if f not in TEXT:return np.nan,False
        # eICU observed format: 4-->(E4) spontaneous. Require agreement of
        # both numeric codes, component letter, component range and known phrase.
        # Do not interpret 'Flaccid' alone as an elicited absent motor response.
        if s in TEXT[f]:return float(TEXT[f][s]),False
        arrow=re.fullmatch(r'([1-6])\s*-->\s*\(\s*([emv])([1-6])\s*\)\s*(.+)',s)
        if arrow:
            n,letter,inner,phrase=arrow.groups(); n=int(n)
            if letter==f[-1].lower() and n==int(inner) and TEXT[f].get(phrase)==n:
                return float(n),False
            return np.nan,False
        m=re.fullmatch(r'([1-6])\s*[-.:)]\s*(.+)',s)
        if m and TEXT[f].get(m[2])==int(m[1]):return float(m[1]),False
        return np.nan,False

    def recover_eicu(ref,audit,a,maps):
        """Use only the exact existing GCS label/context keys, and ready raw rows.
        Numeric observations are already in the ledger. Unrecognized text is not
        guessed. Aggregate counts only are exported outside the patient files.
        """
        path=ref.locate(a.events/'eicu','nursecharting'); hdr=ref.header(path); labels,_=audit.schema('eicu','nursecharting',hdr)
        rules=maps[(maps.database=='eicu')&(maps.source_table=='nursecharting')&maps[F].isin(GCS)]
        rules=rules[['label','label_context',F]].drop_duplicates();check(not rules.duplicated(['label','label_context']).any(),'GCS raw keys ambiguous')
        cols=list(dict.fromkeys([ID,PID,OBS,AV,'nursingchartvalue']+labels));parts=[];counts={'raw_text_matched':0,'raw_text_decoded':0,'raw_text_unrecognized':0,'raw_text_untestable':0}
        for b in audit.event_batches(ref,path,a.chunksize,cols):
            b=b.reset_index(drop=True);_,lab,ctx=audit.labels_for(b,'eicu','nursecharting',labels,{})
            b['label']=lab;b['label_context']=ctx;b=b.merge(rules,on=['label','label_context'],how='inner',validate='many_to_one'); b=b[b.nursingchartvalue.notna()&b.nursingchartvalue.str.strip().ne('')&num(b.nursingchartvalue).isna()].copy()
            if b.empty:continue
            parsed=[text_gcs(s,f) for s,f in zip(b.nursingchartvalue,b[F])];b[V]=[x[0] for x in parsed];bad=np.array([x[1] for x in parsed]); counts['raw_text_matched']+=len(b);counts['raw_text_decoded']+=int(b[V].notna().sum());counts['raw_text_untestable']+=int(bad.sum());counts['raw_text_unrecognized']+=int((b[V].isna()&~bad).sum())
            b['quality_flag']=np.where(bad,'gcs_untestable_review','text_decoded');b=b[b[V].notna()|bad].copy();b[UNIT]='score';b[SRC]='nursecharting';b[END]=np.nan;b[ART]=np.nan;b['specimen_id']='';b['dedup_status']='';parts.append(b[COLS])
        return (pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=COLS)),counts

    def gcs(g,h):
        """Same-time E/M/V, median duplicates; direct total preferred if consistent.
        Do not assign verbal=1 solely due to intubation or impute normal GCS.
        Flag contemporaneous negative RASS, not a proof of pharmacologic sedation.
        """
        z=g[g[F].isin(GCS)].copy(); keys=[ID,PID,OBS]; out=[]
        if z.empty:return pd.DataFrame(columns=GOUT)
        blocked=z[z.quality_flag.str.contains('intubation|untestable',case=False,regex=True,na=False)][keys].drop_duplicates()
        z=z[z[V].notna()].copy()
        for f,(lo,hi) in GC_RANGE.items():z=z[~z[F].eq(f)|(z[V].between(lo,hi)&z[V].eq(z[V].round()))]
        if z.empty:return pd.DataFrame(columns=GOUT)
        q=z.groupby(keys+[F],sort=False).agg(val=(V,'median'),clock=(AV,'max'),n=(V,'nunique')).reset_index()
        # Direct conflicting totals and fractional component medians are ambiguous.
        q=q[q.val.eq(q.val.round())&(~q[F].eq('GCS_total_direct')|q.n.eq(1))]
        if q.empty:return pd.DataFrame(columns=GOUT)
        p=q.pivot(index=keys,columns=F,values=['val','clock']);p.columns=[f+('_av' if k=='clock' else '') for k,f in p.columns];p=p.reset_index()
        for f in GCS:
            for c in (f,f+'_av'):
                if c not in p:p[c]=np.nan
        p['sum']=p[GCS[:3]].sum(axis=1,min_count=3); direct=p.GCS_total_direct
        p['GCS']=direct.combine_first(p['sum']);p['method']=np.where(direct.notna(),'direct_total','same_timestamp_components')
        p[AV]=p.GCS_total_direct_av.where(direct.notna(),p[[f+'_av' for f in GCS[:3]]].max(axis=1))
        p=p[p.GCS.notna()&(~(direct.notna()&p['sum'].notna())|direct.eq(p['sum']))].copy()
        p=p.merge(blocked.assign(block=True),on=keys,how='left');p=p[~p.block.eq(True)].copy()
        rass=g[g[F].eq('RASS')&g[V].lt(0)][[ID,OBS]].drop_duplicates().assign(sedation_review=True)
        p=p.merge(rass,on=[ID,OBS],how='left');p['sedation_review']=p.sedation_review.eq(True);p['landmark_hours']=h
        return p[GOUT]

    def candidates(ref,a,db,t,cols):
        """Read both partitions; individual downstream rules decide eligibility."""
        folder=a.input/db/'intervention_candidates';parts=[]
        for suffix in ('','_not_ready'):
            p=ref.locate(folder,t+suffix); hdr=ref.header(p);check(set(cols)<=set(hdr),f'Missing {db}/{t} fields: {set(cols)-set(hdr)}'); b=read(ref,p,a.chunksize,cols);b['partition']='not_ready' if suffix else 'ready';parts.append(b)
        return pd.concat(parts,ignore_index=True)

    def prepare_interventions(ref,a,db,c):
        """Explicit candidate rates/volumes only. No cumulative totals or inferred concentration."""
        base=[ID,PID,OBS,AV]; val=base+['candidate_feature','candidate_unit','candidate_value'];
        if db=='mimic':
            drugs=candidates(ref,a,db,'inputevents',val+[INTEND,'statusdescription']); urine=candidates(ref,a,db,'outputevents',val+['itemid']); vent=candidates(ref,a,db,'procedureevents',base+[INTEND,'itemid','statusdescription'])
            drugs=drugs[~drugs.statusdescription.str.lower().isin(['rewritten','cancelled','canceled'])].copy();vent=vent[~vent.statusdescription.str.lower().isin(['rewritten','cancelled','canceled'])&vent.itemid.eq('225792')].copy(); vent['start']=vent[OBS];vent['stop']=vent[INTEND]
            urine['channel']=urine.itemid
        else:
            drugs=candidates(ref,a,db,'infusiondrug',val+['drugname','drugrate','patientweight']); urine=candidates(ref,a,db,'intakeoutput',val+['celllabel','cellpath']);vent=candidates(ref,a,db,'respiratorycare',base+['airwaytype','ventstartoffset','ventendoffset'])
            # Official eICU: infusionOffset and respCareStatusOffset are ENTRY offsets.
            # They are not independent observation timestamps or evidence of duration.
            drugs[AV]=drugs[OBS];vent[AV]=vent[OBS];drugs[INTEND]=np.nan
            # Explicit mass/time units plus contemporaneous recorded kg only.
            native=drugs.drugname.str.extract(r'\(([^()]*)\)\s*$',expand=False).str.lower().str.strip(); weight=num(drugs.patientweight); rate=num(drugs.drugrate); ok=native.isin(['mcg/min','mg/min'])&weight.between(2,500)&rate.ge(0)&np.isfinite(rate); drugs.loc[ok,'candidate_value']=rate[ok]*np.where(native[ok].eq('mg/min'),1000.,1.)/weight[ok];drugs.loc[ok,'candidate_unit']='mcg/kg/min'
            vent=vent[vent.airwaytype.str.strip().str.lower().isin(['oral ett','nasal ett','endotracheal tube','ett','tracheostomy'])].copy();vent['start']=num(vent.ventstartoffset);vent['stop']=num(vent.ventendoffset)
            urine['channel']=urine.cellpath+'|'+urine.celllabel
        for z in (drugs,urine,vent):
            check(z[ID].map(c[PID]).eq(z[PID]).fillna(False).all(),db+': intervention cohort mismatch')
            for k in (OBS,AV):z[k]=num(z[k])
            z.drop(z.index[~(z[OBS].ge(0)&z[OBS].le(z[ID].map(c._cutoff)))],inplace=True)
        for z in (drugs,urine):z['candidate_value']=num(z.candidate_value)
        drugs[INTEND]=num(drugs[INTEND]);vent['start']=num(vent.start);vent['stop']=num(vent.stop)
        return drugs,urine,vent

    def pair_pf(g,vent,t,tol):
        """Confirmed arterial samples only; prior FiO2 within tolerance, available
        by landmark. Conflicting same-time FiO2 values are not averaged. Prefer
        same specimen where both fields are present. No assumed room-air value.
        """
        gas=window(g[g[F].eq('pO2_blood')&g[ART].le(t)&g[V].gt(0)],t)
        fio=g[g[F].eq('FiO2')&g[V].between(20,100)&g[OBS].ge(0)]
        if gas.empty or fio.empty:return pd.DataFrame({ID:pd.Series(dtype='string'),'pf':pd.Series(dtype=float),'invasive':pd.Series(dtype=bool),'gap_minutes':pd.Series(dtype=float)})
        q=fio.groupby([ID,OBS]).agg(n=(V,'nunique'),fio=(V,'first')).reset_index();q=q[q.n.eq(1)].drop(columns='n').rename(columns={OBS:'fio_time'})
        if q.empty:return pd.DataFrame({ID:pd.Series(dtype='string'),'pf':pd.Series(dtype=float),'invasive':pd.Series(dtype=bool),'gap_minutes':pd.Series(dtype=float)})
        gas=gas[[ID,OBS,V,'specimen_id',SRC]].copy(); gas['row']=np.arange(len(gas))
        # merge_asof requires global time ordering, not ID-first ordering.
        p=pd.merge_asof(gas.sort_values(OBS),q.sort_values('fio_time'),left_on=OBS,right_on='fio_time',by=ID,direction='backward',tolerance=float(tol))
        sp=fio[fio.specimen_id.ne('')&fio[SRC].eq('labevents')].groupby([ID,'specimen_id',OBS]).agg(n=(V,'nunique'),same=(V,'first')).reset_index();sp=sp[sp.n.eq(1)].drop(columns='n')
        if len(sp):
            p=p.merge(sp,on=[ID,'specimen_id',OBS],how='left',validate='many_to_one');m=p['same'].notna()&p[SRC].eq('labevents');p.loc[m,'fio']=p.loc[m,'same'];p.loc[m,'fio_time']=p.loc[m,OBS]
        p=p[p.fio.notna()].copy();p['pf']=p[V]/(p.fio/100);p['gap_minutes']=p[OBS]-p.fio_time
        # Only completed, recorded invasive intervals. Do not infer a future end
        # or infer no ventilation from absence of a matching interval.
        v=vent[vent[AV].le(t)&vent.start.ge(0)&vent.stop.le(t)&vent.stop.le(vent[AV])&vent.stop.ge(vent.start)&vent[AV].ge(vent[OBS])]
        if len(p) and len(v):
            r=p[['row',ID,OBS]].merge(v[[ID,'start','stop']],on=ID,how='inner');yes=set(r.loc[r[OBS].ge(r.start)&r[OBS].le(r.stop),'row']);p['invasive']=p.row.isin(yes)
        else:p['invasive']=False
        return p[[ID,'pf','invasive','gap_minutes']]

    def grades(s,thresholds,down=False):
        z=pd.Series(np.nan,index=s.index,dtype=float);z.loc[s.notna()]=0
        for k,b in enumerate(thresholds,1):z.loc[s.lt(b) if down else s.ge(b)]=k
        return z

    def max2(a,b):return pd.concat([a,b],axis=1).max(axis=1)

    def drug_scores(drugs,t,db):
        """Observed dose evidence; MIMIC completed >=1h, eICU point-dose proxy.
        Neither absence nor zero dose proves no exposure across a 24h window.
        """
        lo=max(0,t-1440);z=drugs[drugs[AV].le(t)&drugs[AV].ge(drugs[OBS])&drugs.candidate_unit.eq('mcg/kg/min')&drugs.candidate_value.gt(0)].copy()
        if db=='mimic':
            z=z[z[INTEND].le(t)&z[INTEND].le(z[AV])&(z[INTEND]-z[OBS].clip(lower=lo)).ge(60)]
        else:z=window(z,t)
        v=z.candidate_value;f=z.candidate_feature;z['grade']=np.nan
        z.loc[f.eq('Dobutamine_rate'),'grade']=2
        for drug in ('Epinephrine_rate','Norepinephrine_rate'):
            z.loc[f.eq(drug),'grade']=np.where(v[f.eq(drug)].gt(.1),4,3)
        m=f.eq('Dopamine_rate');z.loc[m,'grade']=np.select([v[m].gt(15),v[m].gt(5)],[4,3],default=2)
        return z.groupby(ID).grade.max()

    def urine_totals(urine,t):
        """Observed urine volume; conservative regular-charting proxy, NOT proof
        of complete urine collection. Exclude ambiguous same-channel conflicts,
        irrigation and duplicate exact channel values. No extrapolation <24h.
        """
        z=window(urine[urine[AV].le(t)&urine[AV].ge(urine[OBS])&urine.candidate_feature.eq('Urine_volume_candidate')&urine.candidate_unit.eq('mL')&urine.candidate_value.ge(0)],t)
        q=z.groupby([ID,OBS,'channel']).candidate_value.agg(['nunique','first']).reset_index();bad=set(q.loc[q['nunique'].gt(1),ID]);q=q[q['nunique'].eq(1)].copy()
        # Different urine channels at the same time with equal volumes may be
        # duplicated labels; flag and withhold low-volume interpretation.
        dup=q.duplicated([ID,OBS,'first'],keep=False);bad.update(q.loc[dup,ID]);q=q.drop_duplicates([ID,OBS,'first'])
        sums=q.groupby(ID)['first'].sum();times=q[[ID,OBS]].drop_duplicates().sort_values([ID,OBS]);times['gap']=times.groupby(ID)[OBS].diff();r=times.groupby(ID)[OBS].agg(['min','max','count']);gap=times.groupby(ID).gap.max();lo=max(0,t-1440)
        regular=r.index[(t>=1440)&r['count'].ge(4)&r['min'].sub(lo).le(360)&(t-r['max']).le(360)&gap.le(360)&~r.index.isin(bad)]
        return sums,pd.Index(regular)

    def score_snapshot(g,drugs,urine,vent,ids,h,db,fio_minutes):
        t=h*60;g=g[active(g,t)&g[ID].isin(ids)];gc=gcs(g,h);w=window(g,t);idx=pd.Index(ids,name=ID)
        out=pd.DataFrame(index=idx)
        def extreme(fs,how):return w[w[F].isin(fs)].groupby(ID)[V].agg(how).reindex(idx)
        def put(name,s):out['SOFA_'+name]=s.reindex(idx)
        p=pair_pf(g,vent,t,fio_minutes);p['grade']=grades(p.pf,[400,300],True);p.loc[p.invasive&p.pf.lt(200),'grade']=3;p.loc[p.invasive&p.pf.lt(100),'grade']=4
        put('respiration',p.groupby(ID).grade.max());out['PF_min']=p.groupby(ID).pf.min();out['PF_pairs']=p.groupby(ID).size().reindex(idx,fill_value=0);out['PF_invasive_pairs']=p[p.invasive].groupby(ID).size().reindex(idx,fill_value=0)
        # Unknown support only affects the grade when P/F < 200.
        resp_uncertain=p[p.pf.lt(200)&~p.invasive].groupby(ID).size().reindex(idx,fill_value=0).gt(0)
        put('coagulation',grades(extreme(['Platelets'],'min'),[150,100,50,20],True));put('liver',grades(extreme(['Bilirubin_Total'],'max'),[1.2,2,6,12]));
        mapmin=extreme(['ART_MAP','NIBP_MAP'],'min');maps=grades(mapmin,[70],True);dose=drug_scores(drugs,t,db).reindex(idx);put('cardiovascular',max2(maps,dose));out['MAP_min']=mapmin;out['vasopressor_grade_observed']=dose
        cns=window(gc,t).groupby(ID).GCS.min().reindex(idx);put('cns',grades(cns,[15,13,10,6],True));out['GCS_rolling_min']=cns
        out['GCS_cumulative_min']=gc.groupby(ID).GCS.min();out['GCS_cumulative_median']=gc.groupby(ID).GCS.median();out['GCS_cumulative_mean']=gc.groupby(ID).GCS.mean();out['GCS_cumulative_max']=gc.groupby(ID).GCS.max()
        creat=extreme(['Creatinine'],'max');cr=grades(creat,[1.2,2,3.5,5]);u,regular=urine_totals(urine,t);out['urine_volume_observed_mL']=u;out['urine_regular_charting_proxy']=out.index.isin(regular);out['Creatinine_max']=creat
        us=grades(u.reindex(idx),[500,200],True).map({0:0,1:3,2:4});us=us.where(out.urine_regular_charting_proxy);put('renal',max2(cr,us))
        # Observed score proxy only if all six have evidence. Missing organ != 0.
        parts=['SOFA_'+k for k in ORG];out['SOFA_components_available']=out[parts].notna().sum(axis=1);out['SOFA_observed']=out[parts].sum(axis=1,min_count=6)
        out['SOFA_observed_partial_sum']=out[parts].sum(axis=1,min_count=1)
        out['respiratory_support_uncertain']=resp_uncertain
        # A complete-evidence score is not identifiable from missing treatment
        # records, incomplete urine collection or unknown sedation. Keep explicit
        # uncertainty rather than passing this proxy as a validated SOFA predictor.
        out['cardiovascular_evidence_incomplete']=True;out['renal_evidence_incomplete']=cr.ne(4)
        out['GCS_observations']=gc.groupby(ID).size().reindex(idx,fill_value=0);out['GCS_same_time_negative_RASS_observations']=gc[gc.sedation_review.astype(bool)].groupby(ID).size().reindex(idx,fill_value=0);out['early_incomplete_lookback']=h<24;out['landmark_hours']=h;out['window_start_minutes']=max(0,t-1440);out['window_end_minutes']=t
        return out.reset_index(),gc

    METHODS={
     'reference':'https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/score/sofa.sql',
     'eicu_infusion':'https://eicu.mit.edu/eicutables/infusiondrug/', 'eicu_io':'https://eicu.mit.edu/eicutables/intakeoutput/', 'eicu_resp':'https://eicu.mit.edu/eicutables/respiratorycare/',
     'score':'SOFA_observed is a provisional six-observed-component proxy, NOT validated conventional SOFA. Partial sum is audit only; no missing component is imputed to zero. No final SOFA predictor selected in 04b.',
     'window':'(t-24h,t] clipped to ICU admission; include 0 at initial window. Early scores are truncated-lookback estimates.',
     'GCS':'Same timestamp components, median duplicate values, integer values only, direct total if consistent; block explicit untestable/intubated flags. Negative same-time RASS flagged, no sedation correction. eICU exact text whitelist, including structured arrow codes with agreeing component, scores and phrase; unknown text (including Flaccid) left missing.',
     'respiration':'Confirmed arterial gas, prior measured FiO2 (no assumed room air), known by landmark; documented completed invasive ventilation intervals only, with interval end no later than entry time. Unknown support may underestimate scores. No use of future interval ends.',
     'cardiovascular':'MAP and positive explicitly normalized rates. MIMIC completed >=60 minutes within window with end no later than recorded time; eICU infusionOffset is documented entry clock, point dose proxy (duration unverified); explicit mcg/min or mg/min converted using same-row documented kg only. Missing drug records do not establish non-use.',
     'renal':'Creatinine and observed urine volumes. Low-volume criterion only after 24h with provisional regular charting (>=4 distinct times, gaps and edge gaps <=6h, no ambiguous overlaps). Not proof of complete collection; no early extrapolation. No cumulative totals.',
     'reference_only':'Retrospective MIMIC reference isolated in separate comparison file; endtime does not certify storetime availability. No reference-based predictor.',
     'provisional':'RespiratoryCharting modes, noninvasive ventilation and unresolved doses are not used to infer invasive support. All 93 common concepts remain; no new patient exclusion. Review at 04c before selecting any SOFA predictor.'}

    def run_db(ref,audit,a,stage,db,c,expected,elig,maps):
        c=c.set_index(ID);ledger=ref.locate(a.input/db,'events_versioned');g=read(ref,ledger,a.chunksize,COLS);check(len(g)==int(expected.ledger_rows),db+': ledger row count mismatch')
        g=g[g[F].isin(UNITS)].copy();check(g[F].map(UNITS).eq(g[UNIT]).all(),'Score units mismatch')
        counts={}
        if db=='eicu':
            extra,counts=recover_eicu(ref,audit,a,maps);g=pd.concat([g,extra],ignore_index=True) if len(extra) else g
        for k in (OBS,AV,END,ART,V):g[k]=num(g[k])
        for k in (ID,PID,F,UNIT,SRC,'quality_flag','specimen_id','dedup_status'):g[k]=g[k].astype('string').fillna('')
        check((g[ID].map(c[PID]).eq(g[PID])&g[OBS].ge(0)&g[AV].ge(g[OBS])&g[AV].le(g[ID].map(c._cutoff))).fillna(False).all(),db+': score event clock/cohort violation')
        # Ambiguous cross-source overlap must not affect a score twice; keep lab
        # observations, withhold ambiguous chart observations for score derivation.
        g=g[~(g[SRC].eq('chartevents')&g.dedup_status.eq('ambiguous_lab_overlap'))]
        drugs,urine,vent=prepare_interventions(ref,a,db,c);outdir=stage/db;outdir.mkdir();allrows=[];cov=[];qc=[];comparisons=[];gc_methods=[];evidence=[];component_compare=[]
        reference=None;hourly=None;ref_parts=[]
        if db=='mimic':
            p=ref.locate(a.input/db/'sofa_reference','landmark_sofa_reference');reference=read(ref,p,a.chunksize,[ID,'landmark_hours','SOFA_reference_rolling','SOFA_reference_first24h','reference_end_offset_minutes']);check(not reference.duplicated([ID,'landmark_hours']).any(),'Reference duplicate');check(reference.SOFA_reference_rolling.dropna().between(0,24).all() and reference.SOFA_reference_first24h.dropna().between(0,24).all(),'Invalid reference range');check((reference.reference_end_offset_minutes.le(reference.landmark_hours*60)|reference.reference_end_offset_minutes.isna()).all(),'Future reference hour');check(not reference.loc[reference.landmark_hours.lt(24),'SOFA_reference_first24h'].notna().any(),'Premature first24h reference')
            try: hp=ref.locate(a.input/db/'sofa_reference','hourly_sofa_reference')
            except FileNotFoundError: hp=None
            if hp is not None:
                ref_parts=[x for x in ORG if x+'_24hours' in ref.header(hp)]
                if ref_parts:
                    hourly=read(ref,hp,a.chunksize,[ID,'end_offset_minutes']+[x+'_24hours' for x in ref_parts]);check(not hourly.duplicated([ID,'end_offset_minutes']).any(),'Duplicate hourly reference')
        for h in HOURS:
            ids=c.index[c._eligible_end.gt(h*60)];check(len(ids)==int(elig.loc[h]),f'{db} {h}h eligibility mismatch')
            z,gc=score_snapshot(g,drugs,urine,vent,ids,h,db,a.fio2_minutes);z[PID]=z[ID].map(c[PID]);check(len(z)==len(ids) and not z[ID].duplicated().any(),'Score row mismatch');check(z.SOFA_observed.dropna().between(0,24).all() and gc.GCS.dropna().between(3,15).all(),'Invalid derived score');check(gc[AV].le(h*60).all(),'GCS future availability')
            ref.save(gc,outdir/f'gcs_landmark_{h:02d}',a.format);allrows.append(z)
            for f in ['SOFA_'+x for x in ORG]+['SOFA_observed','GCS_cumulative_min']:
                x=z[f].dropna();cov.append(dict(database=db,landmark_hours=h,feature_name=f,eligible_patients=len(ids),patients_available=len(x),coverage_pct=100*len(x)/len(ids) if len(ids) else np.nan,minimum=x.min() if len(x) else np.nan,median=x.median() if len(x) else np.nan,maximum=x.max() if len(x) else np.nan))
            evidence.append(dict(database=db,landmark_hours=h,eligible_patients=len(ids),pafi_pairs=int(z.PF_pairs.sum()),patients_with_pafi=int(z.PF_pairs.gt(0).sum()),patients_with_invasive_pafi=int(z.PF_invasive_pairs.gt(0).sum()),patients_with_unknown_support_low_pafi=int(z.respiratory_support_uncertain.sum()),patients_with_dose_evidence=int(z.vasopressor_grade_observed.notna().sum()),patients_with_urine_volume=int(z.urine_volume_observed_mL.notna().sum()),patients_with_regular_urine_proxy=int(z.urine_regular_charting_proxy.sum())))
            for n,k in z.SOFA_components_available.value_counts().items():qc.append(dict(database=db,landmark_hours=h,components_available=int(n),patients=int(k)))
            for m,s in gc.groupby('method'):gc_methods.append(dict(database=db,landmark_hours=h,method=m,observations=len(s),patients=s[ID].nunique(),same_time_negative_RASS=int(s.sedation_review.sum())))
            if reference is not None:
                r=reference[reference.landmark_hours.eq(h)];check(set(r[ID])==set(ids),'Reference eligibility mismatch');x=z[[ID,'landmark_hours','SOFA_observed','SOFA_components_available']].merge(r,on=[ID,'landmark_hours'],validate='one_to_one');v=x.dropna(subset=['SOFA_observed','SOFA_reference_rolling']);d=v.SOFA_observed-v.SOFA_reference_rolling
                comparisons.append(dict(database=db,landmark_hours=h,reference_available=int(x.SOFA_reference_rolling.notna().sum()),paired=len(v),mae=d.abs().mean(),rmse=np.sqrt((d*d).mean()),mean_difference=d.mean(),sd_difference=d.std(),spearman=v.SOFA_observed.rank().corr(v.SOFA_reference_rolling.rank()) if len(v)>1 and v.SOFA_observed.nunique()>1 and v.SOFA_reference_rolling.nunique()>1 else np.nan,exact_agreement_pct=100*d.eq(0).mean() if len(d) else np.nan));ref.save(x,outdir/f'reference_comparison_{h:02d}',a.format)
                if hourly is not None:
                    r2=z[[ID,'landmark_hours']+['SOFA_'+k for k in ref_parts]].merge(r[[ID,'reference_end_offset_minutes']],on=ID,validate='one_to_one').merge(hourly,left_on=[ID,'reference_end_offset_minutes'],right_on=[ID,'end_offset_minutes'],how='left',validate='many_to_one')
                    for k in ref_parts:
                        vv=r2[['SOFA_'+k,k+'_24hours']].dropna();dd=vv.iloc[:,0]-vv.iloc[:,1];component_compare.append(dict(database=db,landmark_hours=h,component=k,paired=len(dd),mae=dd.abs().mean(),mean_difference=dd.mean(),exact_agreement_pct=100*dd.eq(0).mean() if len(dd) else np.nan))
            print(f'{db} {h:02d}h: {len(ids):,} eligible; {z.SOFA_observed.notna().sum():,} six-component proxies',flush=True)
        result=pd.concat(allrows,ignore_index=True);check(len(result)==int(expected.expected_landmark_rows),'Total score rows disagree');ref.save(result,outdir/'landmark_scores',a.format)
        return cov,qc,gc_methods,comparisons,[dict(database=db,**counts,drug_candidates=len(drugs),urine_candidates=len(urine),ventilation_interval_candidates=len(vent))],evidence,component_compare


    def run(a, ref, audit, harm, comm, rank, size):
        stage=None;setup=None
        if rank==0:
            try:
                a.output=a.output.resolve();check(not a.output.exists(),'Output already exists')
                paths={'02':a.events/'02_manifest.json','02a':a.audit/'02a_manifest.json','03b':a.harmonized/'03b_manifest.json','03d':a.input/'03d_manifest.json','04a':a.biomarkers/'04a_manifest.json'};m={k:j(v) for k,v in paths.items()};hashes={k:sha(v) for k,v in paths.items()}
                check(all(x['complete'] for x in m.values()) and all(m[k]['landmarks_hours']==HOURS for k in ('02a','03b','03d','04a')) and m['02']['horizon_hours']==48,'Incompatible upstream stages')
                for k,sp in [('02',a.extract_script),('02a',a.audit_script),('03b',a.harmonize_script),('03d',a.finalize_script),('04a',a.biomarker_script)]:check(sha(sp)==m[k]['script_sha256'],f'{k} script provenance mismatch')
                for k in ('02','02a','03b'):check(m['03d']['upstream_manifest_sha256'][k]==hashes[k],f'{k} lineage mismatch')
                for k in ('02','02a','03d'):check(m['04a'][f'stage{k}_manifest_sha256']==hashes[k],f'04a {k} lineage mismatch')
                registry=a.input/'03d_feature_registry.csv';check(sha(registry)==m['04a']['input_registry_sha256'],'Registry hash mismatch');r=pd.read_csv(registry);check(r.original_common.sum()==74 and r.common_point_mapping.sum()==93 and not r[F].duplicated().any(),'Expected 74/93 registry');check(r.set_index(F).loc[list(UNITS),UNIT].to_dict()==UNITS,'Score registry units mismatch')
                for db in DBS:check(sha(ref.locate(a.input/db,'events_versioned'))==m['04a']['input_ledger_sha256'][db],db+' ledger SHA mismatch')
                q=pd.read_csv(a.input/'03d_database_qc.csv').set_index('database');el=pd.read_csv(a.audit/'02a_landmark_eligibility.csv');el=el[el.landmark_hours.isin(HOURS)];check(len(el)==32 and not el.duplicated(['database','landmark_hours']).any(),'Eligibility mismatch')
                maps=pd.read_csv(a.input/'03d_applied_mappings.csv',dtype=str,keep_default_na=False);check(len(maps)==530 and not maps.mapping_id.duplicated().any(),'Mapping registry mismatch')
                a.output.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.04b_',dir=a.output.parent))
                with tempfile.TemporaryDirectory(dir=stage) as tmp:
                    tmp=Path(tmp);[(tmp/db).mkdir() for db in DBS];aa=SimpleNamespace(input=a.events,cohorts=a.cohorts,mimic_root=a.mimic_root,eicu_root=a.eicu_root,chunksize=a.chunksize);cohorts,_=harm.prepare_cohorts(ref,aa,m['02'],tmp)
                shutil.copy2(registry,stage/'04b_upstream_feature_registry.csv');(stage/'04b_methods.json').write_text(json.dumps({**METHODS,'fio2_tolerance_minutes':a.fio2_minutes},indent=2));setup=(None,stage,cohorts,q,el,maps,hashes)
            except Exception:
                if stage:shutil.rmtree(stage,ignore_errors=True)
                setup=(traceback.format_exc(),None,None,None,None,None,None)
        if comm:setup=comm.bcast(setup,root=0)
        err,stage,cohorts,q,el,maps,hashes=setup
        if err:raise RuntimeError(err)
        results=[];errors=[]
        for i,db in enumerate(DBS):
            if i%size!=rank:continue
            try:results.append(run_db(ref,audit,a,stage,db,cohorts[db],q.loc[db],el[el.database.eq(db)].set_index('landmark_hours').eligible_strict_observation_bound,maps))
            except Exception:errors.append(db+': '+traceback.format_exc())
        gathered=comm.gather((results,errors),root=0) if comm else [(results,errors)];err=None
        if rank==0:
            try:
                es=[e for _,ee in gathered for e in ee];check(not es,'\n'.join(es));rr=[r for rs,_ in gathered for r in rs];check(len(rr)==2,'Missing database')
                for i,k in enumerate(['coverage','component_completeness','gcs_methods','reference_comparison','source_qc','intervention_evidence','reference_component_comparison']):
                    report=pd.DataFrame([x for r in rr for x in r[i]])
                    if report.empty and k=='reference_component_comparison':report=pd.DataFrame(columns=['database','landmark_hours','component','paired','mae','mean_difference','exact_agreement_pct'])
                    if report.empty and k=='gcs_methods':report=pd.DataFrame(columns=['database','landmark_hours','method','observations','patients','same_time_negative_RASS'])
                    report.to_csv(stage/f'04b_{k}.csv',index=False)
                manifest=dict(complete=True,stage='04b',script_sha256=sha(Path(__file__)),upstream_manifest_sha256=hashes,mpi_ranks=size,landmarks_hours=HOURS,expanded_common=93,score_role='provisional observed proxy; reference audit only',fio2_tolerance_minutes=a.fio2_minutes,expected_rows={db:int(q.loc[db].expected_landmark_rows) for db in DBS});(stage/'04b_manifest.json').write_text(json.dumps(manifest,indent=2));check(not a.output.exists(),'Output already exists');stage.rename(a.output);print('Completed:',a.output,flush=True)
            except Exception:err=traceback.format_exc();shutil.rmtree(stage,ignore_errors=True)
        if comm:err=comm.bcast(err,root=0)
        if err:raise RuntimeError(err)

    return SimpleNamespace(**{k:v for k,v in locals().items() if not k.startswith("_")})

# ===== 04c: 04c_audit_p6_derived_features(1).py =====
def validate_baseline_bmi(b,c,db,lo,hi):
    """04c: verify keys, provenance, source-specific clocks and arithmetic."""
    def require(ok,msg):
        if not bool(ok): raise ValueError(f'{db} BMI: {msg}')
    def num(x): return pd.to_numeric(x,errors='raise').astype(float)
    height,weight=num(b.height),num(b.weight)
    ho,ha,wo,wa=map(num,(b.height_observed,b.height_available,b.weight_observed,b.weight_available))
    src=b.height_source.astype('string'); wsrc=b.weight_source.astype('string')
    late=src.eq('early_chart_late_store'); omr=src.eq('prior_omr'); early=src.eq('chart_by_3h'); eicu=src.eq('eicu_admission'); missing=src.eq('missing')
    require(src.isin(['early_chart_late_store','prior_omr','chart_by_3h','eicu_admission','missing']).all(),'invalid source')
    require(height.isna().eq(missing).all(),'height/source mismatch')
    require(height.dropna().between(100,250).all() and weight.dropna().between(2,500).all(),'component ranges')
    require(b.height_retrospective.astype(str).str.lower().eq(late.map({True:'true',False:'false'})).all(),'retrospective flag')
    require(wo.isna().eq(weight.isna()).all() and wa.isna().eq(weight.isna()).all(),'weight clocks')
    require((weight.isna() | (wo.le(wa)&wa.le(180 if db=='mimic' else 0))).all(),'weight cutoff')
    require(wsrc.eq(pd.Series(np.where(weight.notna(),'chart_by_3h' if db=='mimic' else 'eicu_admission','missing'),index=b.index)).all(),'weight source')
    require(ho.isna().eq(omr|missing).all() and ha.isna().eq(omr|missing).all(),'height clocks missing or fabricated')
    require((~(early|late|eicu) | (ho.le(ha)&ho.le(180))).all(),'height observation cutoff')
    require((~early|ha.le(180)).all() and (~late|ha.gt(180)).all(),'height availability cutoff')
    days=num(b.omr_days); date=pd.to_datetime(b.omr_height_date,errors='coerce')
    require(days.notna().eq(omr).all() and date.notna().eq(omr).all(),'OMR date provenance')
    if db=='mimic':
        require(not eicu.any(),'wrong database height source')
        admit=b[ID].map(c._admit); hospital=b[ID].map(pd.to_datetime(c.admittime))
        start=(hospital-admit).dt.total_seconds()/60
        end=b[ID].map(c._eligible_end)
        require((weight.isna() | (wo.ge(start)&(wa.le(0)|wa.le(end)))).all(),'weight observation interval')
        require((~(early|late) | (ho.ge(start)&ho.le(end))).all(),'height observation interval')
        require((~early | (ha.le(0)|ha.le(end))).all(),'early height availability interval')
        require((~omr | (days.gt(0)&date.lt(admit.dt.normalize())&days.eq((admit.dt.normalize()-date).dt.days))).all(),'OMR must precede ICU calendar date')
    else:
        require(not (early|late|omr).any(),'wrong database height source')
        require((height.isna() | (ho.eq(0)&ha.eq(0))).all() and (weight.isna() | (wo.eq(0)&wa.eq(0))).all(),'eICU admission clock assumption')
    raw=weight/(height/100.)**2
    require(np.isclose(num(b.BMI_admission),raw,equal_nan=True,rtol=1e-10,atol=1e-10).all(),'BMI arithmetic')
    expected=raw.where(raw.between(lo,hi)&~late)
    require(np.isclose(num(b.BMI_causal_reference),expected,equal_nan=True,rtol=1e-10,atol=1e-10).all(),'causal sensitivity BMI mismatch')


def _stage04c_namespace():
    ID='p6_stay_id'; PID='p6_patient_id'; F='feature_name'; V='value'
    OBS='p6_event_offset_minutes'; AV='p6_available_offset_minutes'; END='valid_until_minutes'
    HOURS=list(range(3,49,3)); DBS=('mimic','eicu')
    ORG=['respiration','coagulation','liver','cardiovascular','cns','renal']
    PARTS=['SOFA_'+s for s in ORG]
    BIO=['ANC','ALC','NLR','PLR','RAR','PP_NIBP','PP_ART','ePWV_NIBP','ePWV_ART']
    # Review thresholds only, not clinical reference ranges or rejection rules.
    LIMITS={'ANC':(0,100),'ALC':(0,50),'NLR':(0,100),
            'PLR':(0,1000),'RAR':(0,30),'PP_NIBP':(0,200),'PP_ART':(0,200),
            'ePWV_NIBP':(0,30),'ePWV_ART':(0,30)}


    def require(ok,message):
        if not bool(ok): raise ValueError(message)


    def sha(path):
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        return h.hexdigest()


    def load_module(path,name):
        spec=importlib.util.spec_from_file_location(name,path)
        mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


    def number(s): return pd.to_numeric(s,errors='coerce').astype(float)


    def same(a,b):
        # Empty GCS snapshots can yield object-typed NaNs after reindexing.
        return np.isclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=1e-10,atol=1e-10,equal_nan=True)


    def read(ref,path,cols=None):
        """Preserve native numeric clocks and identifier strings."""
        names=ref.header(path)
        cols=list(names.values()) if cols is None else list(cols)
        original=[names[c.lower()] for c in cols]
        if path.suffix=='.parquet':
            x=pd.read_parquet(path,columns=original)
        else:
            text={ID,PID,F,'specimen_id','sample_key','source_pair','source_table','method',
                  'component_a','component_b','target_unit','dedup_status','quality_flag'}
            x=pd.read_csv(path,usecols=original,dtype={n:'string' for c,n in zip(cols,original) if c in text},float_precision='round_trip')
        x=x.rename(columns=dict(zip(original,cols)))
        for k in (ID,PID):
            if k in x:x[k]=x[k].astype('string')
        return x[cols]


    def stats(x):
        x=number(x).dropna()
        return dict(n=len(x),minimum=x.min(),p01=x.quantile(.01),median=x.median(),p99=x.quantile(.99),maximum=x.max())


    def expected_formula(z,biom):
        """Recalculate all formulas from the stored effective component values."""
        a=number(z.component_a_value); b=number(z.component_b_value); f=z[F]
        out=pd.Series(np.nan,index=z.index,dtype=float)
        m=f.isin(['ANC','ALC']); computed=m&z.method.eq('WBC_times_percent')
        out.loc[m&~computed]=a[m&~computed];out.loc[computed]=a[computed]*b[computed]/100
        m=f.isin(['NLR','PLR','RAR']);out.loc[m]=a[m]/b[m].where(b[m].gt(0))
        m=f.str.startswith('PP_');out.loc[m]=a[m]-b[m]
        m=f.str.startswith('ePWV_');out.loc[m]=biom.epwv(number(z.age_used[m]),a[m],b[m])
        return out


    def cbc_check(z,ledger,db,h):
        """Check direct and calculated counts against a uniquely identified WBC.

        Never match a chart-only count to an arbitrary laboratory sample. eICU
        same-time lab records are a proxy, not proven specimen identity.
        """
        counts=z[z[F].isin(['ANC','ALC'])].copy()
        counts['same_sample_wbc']=np.nan
        counts['same_sample_anc_plus_alc']=np.nan
        if counts.empty:return counts
        src='labevents' if db=='mimic' else 'lab'
        lab=ledger[ledger[F].eq('WBC')&ledger.source_table.eq(src)&ledger[AV].le(h*60)&ledger[OBS].le(h*60)&(ledger[END].isna()|ledger[END].gt(h*60))].copy()
        lab['sample_key']=lab.specimen_id.fillna('').astype(str) if db=='mimic' else ''
        counts['sample_key']=counts.sample_key.fillna('').astype(str)
        key=[ID,OBS,'sample_key']
        if db=='mimic':lab=lab[lab.sample_key.ne('')]
        w=lab.groupby(key,dropna=False)[V].agg(['nunique','first']).reset_index(); w=w[w['nunique'].eq(1)].rename(columns={'first':'_wbc'})
        mask=counts.source_pair.eq(src)&(counts.sample_key.ne('') if db=='mimic' else True)
        # Use a row identifier to avoid accidentally merging duplicate index values.
        counts['_row']=np.arange(len(counts)); x=counts.loc[mask,key+['_row']].merge(w[key+['_wbc']],on=key,how='left',validate='many_to_one')
        counts['same_sample_wbc']=counts._row.map(x.set_index('_row')._wbc)
        p=counts.loc[mask].groupby(key+[F])[V].agg(['nunique','first']).reset_index();p=p[p['nunique'].eq(1)]
        if len(p):
            q=p.pivot(index=key,columns=F,values='first')
            if {'ANC','ALC'}<=set(q):
                q['_sum']=q.ANC+q.ALC; y=counts.loc[mask,key+['_row']].merge(q[['_sum']].reset_index(),on=key,how='left',validate='many_to_one');counts['same_sample_anc_plus_alc']=counts._row.map(y.set_index('_row')._sum)
        return counts.drop(columns='_row')


    def biomarker_audit(z,ledger,biom,db,h,ids,registry,tol):
        require(z.landmark_hours.eq(h).all() and z[ID].isin(ids.index).all(),'Biomarker landmark/cohort mismatch')
        require(z[PID].eq(z[ID].map(ids)).fillna(False).all(),'Biomarker patient ID mismatch')
        require(z[F].isin(BIO).all() and z.target_unit.eq(z[F].map(registry)).all(),'Biomarker registry mismatch')
        for k in (V,OBS,AV,'component_a_value','component_b_value','component_a_time','component_b_time','component_a_available','component_b_available','age_used'):z[k]=number(z[k])
        require(np.isfinite(z[V]).all() and z[V].ge(0).all(),'Invalid derived values')
        for k in (OBS,AV,'component_a_time','component_a_available'):
            require(np.isfinite(z[k]).all() and z[k].le(h*60).all(),f'Invalid or future {k}')
        has_b=z.component_b.fillna('').ne('')
        for k in ('component_b_time','component_b_available','component_b_value'):
            require(np.isfinite(z.loc[has_b,k]).all(),f'Missing second component {k}')
        require(z.component_b_time.dropna().le(h*60).all() and z.component_b_available.dropna().le(h*60).all(),'Future second component')
        require(z.component_a_available.ge(z.component_a_time).all() and z.loc[has_b,'component_b_available'].ge(z.loc[has_b,'component_b_time']).all(),'Component availability before observation')
        require(same(z[OBS],z[['component_a_time','component_b_time']].max(axis=1)).all() and same(z[AV],z[['component_a_available','component_b_available']].max(axis=1)).all(),'Derived effective clock mismatch')
        require(same(z[V],expected_formula(z,biom)).all(),'Derived arithmetic mismatch')
        a=z.component_a_value;b=z.component_b_value;f=z[F];gap=(z.component_a_time-z.component_b_time).abs()
        require(gap[f.eq('RAR')].le(tol*60+1e-9).all(),'RAR tolerance violation')
        pressure=f.str.startswith(('PP_','ePWV_'))
        require((gap[pressure].eq(0)&a[pressure].ge(b[pressure])&b[pressure].gt(0)).all(),'Pressure pair violation')
        require(z.loc[f.isin(['NLR','PLR','RAR']),'component_b_value'].gt(0).all(),'Nonpositive denominator')
        flags=[]
        for name,(lo,hi) in LIMITS.items():flags.append((f'{name}_review_range',f.eq(name)&~z[V].between(lo,hi)))
        flags.extend([('zero_pulse_pressure',f.str.startswith('PP_')&z[V].eq(0)),('CBC_percent_out_of_range',f.isin(['ANC','ALC'])&z.method.eq('WBC_times_percent')&~b.between(0,100)),('ratio_denominator_below_0_1',f.isin(['NLR','PLR'])&b.lt(.1))])
        c=cbc_check(z,ledger,db,h); matched=c.same_sample_wbc.notna()
        c['count_above_wbc']=matched&c[V].gt(c.same_sample_wbc+1e-8)
        c['sum_above_wbc']=matched&c.same_sample_anc_plus_alc.gt(c.same_sample_wbc+1e-8)
        cbc=[]
        for (name,method),p in c.groupby([F,'method']):
            cbc.append(dict(database=db,landmark_hours=h,feature_name=name,method=method,observations=len(p),wbc_matched=int(p.same_sample_wbc.notna().sum()),count_above_wbc=int(p.count_above_wbc.sum()),sum_above_wbc=int(p.sum_above_wbc.sum()),patients_flagged=p.loc[p.count_above_wbc|p.sum_above_wbc,ID].nunique()))
        rows=[]; private=[]
        for reason,mask in flags:
            for name,p in z.loc[mask].groupby(F):
                rows.append(dict(database=db,landmark_hours=h,feature_name=name,reason=reason,observations=len(p),patients=p[ID].nunique()))
                private.append(p.assign(review_reason=reason))
        # Keep matched WBC evidence only for problematic or suspicious high counts.
        suspect=c[c.count_above_wbc|c.sum_above_wbc|(c[F].eq('ANC')&c[V].gt(100))|(c[F].eq('ALC')&c[V].gt(50))]
        if len(suspect):private.append(suspect.assign(review_reason='CBC_sample_review'))
        summary=[]
        for name in BIO:
            p=z[f.eq(name)];summary.append(dict(database=db,landmark_hours=h,feature_name=name,eligible_patients=len(ids),patients_available=p[ID].nunique(),observations=len(p),**stats(p[V])))
        return summary,rows,cbc,(pd.concat(private,ignore_index=True) if private else pd.DataFrame())


    def score_audit(s,g,ids,db,h):
        require(not s[ID].duplicated().any() and set(s[ID])==set(ids.index),'Score row/eligibility mismatch')
        require(s[PID].eq(s[ID].map(ids)).fillna(False).all(),'Score patient mismatch')
        require(s.window_start_minutes.eq(max(0,h*60-1440)).all() and s.window_end_minutes.eq(h*60).all(),'SOFA window mismatch')
        for f in PARTS:
            v=s[f].dropna();require(v.between(0,4).all() and v.mod(1).eq(0).all(),'Invalid organ score')
        n=s[PARTS].notna().sum(axis=1);strict=s[PARTS].sum(axis=1,min_count=6);partial=s[PARTS].sum(axis=1,min_count=1)
        require(n.eq(s.SOFA_components_available).all() and same(strict,s.SOFA_observed).all() and same(partial,s.SOFA_observed_partial_sum).all(),'SOFA aggregation mismatch')
        require(g[ID].isin(ids.index).all() and g[PID].eq(g[ID].map(ids)).fillna(False).all(),'GCS cohort mismatch')
        require(g.landmark_hours.eq(h).all() and g[OBS].between(0,h*60).all() and g[AV].between(0,h*60).all() and g[AV].ge(g[OBS]).all(),'GCS clock mismatch')
        require(g.GCS.between(3,15).all() and g.GCS.mod(1).eq(0).all(),'Invalid GCS')
        for stat in ['min','median','mean','max']:
            x=g.groupby(ID).GCS.agg(stat).reindex(s[ID]);require(same(x,s['GCS_cumulative_'+stat]).all(),'GCS aggregate mismatch '+stat)
        # Audit-only sensitivity: missing organ scores set to zero, explicitly
        # not a validated SOFA or a selected predictor. All-missing stays missing.
        # Upper bound reflects ONLY missing components, not uncertainty in measured ones.
        lower=partial;upper=partial+4*(6-n)
        rows=[]
        for name,v in [('SOFA_observed',strict),('SOFA_missing_zero_audit',lower),('SOFA_missing_only_upper_audit',upper),('GCS_cumulative_min',s.GCS_cumulative_min)]+[(k,s[k]) for k in PARTS]:
            rows.append(dict(database=db,landmark_hours=h,feature_name=name,eligible_patients=len(s),patients_available=int(v.notna().sum()),**stats(v)))
        missing=s[PARTS].isna();patterns=missing.apply(lambda x:';'.join(k.removeprefix('SOFA_') for k in PARTS if x[k]) or 'none',axis=1).value_counts()
        pat=[dict(database=db,landmark_hours=h,missing_components=k,patients=int(v)) for k,v in patterns.items()]
        evidence=[]
        for k in ['respiratory_support_uncertain','cardiovascular_evidence_incomplete','renal_evidence_incomplete','urine_regular_charting_proxy','early_incomplete_lookback']:
            evidence.append(dict(database=db,landmark_hours=h,evidence=k,patients=int(s[k].astype(bool).sum())))
        for k in ['PF_pairs','PF_invasive_pairs','vasopressor_grade_observed','urine_volume_observed_mL','GCS_same_time_negative_RASS_observations']:
            mask=s[k].gt(0) if k.endswith(('pairs','observations')) else s[k].notna()
            evidence.append(dict(database=db,landmark_hours=h,evidence=k,patients=int(mask.sum())))
        return rows,pat,evidence,pd.DataFrame({ID:s[ID],'strict':strict,'zero_audit':lower,'upper_audit':upper})


    def agreement(x,y):
        good=x.notna()&y.notna();x=x[good];y=y[good];d=x-y
        return dict(paired=len(d),mae=d.abs().mean(),rmse=np.sqrt((d*d).mean()),mean_difference=d.mean(),sd_difference=d.std(),spearman=x.rank().corr(y.rank()) if len(d)>1 and x.nunique()>1 and y.nunique()>1 else np.nan,exact_agreement_pct=100*d.eq(0).mean() if len(d) else np.nan)


    def review_gcs(ref,audit,score,a,maps,private):
        """Exact raw GCS descriptions stay local, including rare text."""
        path=ref.locate(a.events/'eicu','nursecharting');labels,_=audit.schema('eicu','nursecharting',ref.header(path))
        rules=maps[(maps.database=='eicu')&(maps.source_table=='nursecharting')&maps[F].isin(score.GCS)][['label','label_context',F]].drop_duplicates()
        require(not rules.duplicated(['label','label_context']).any(),'Ambiguous GCS keys')
        cols=list(dict.fromkeys([ID,'nursingchartvalue']+labels));parts=[]
        for b in audit.event_batches(ref,path,a.chunksize,cols):
            _,lab,ctx=audit.labels_for(b,'eicu','nursecharting',labels,{})
            b=b.assign(label=lab,label_context=ctx).merge(rules,on=['label','label_context'],how='inner',validate='many_to_one')
            b=b[b.nursingchartvalue.notna()&b.nursingchartvalue.str.strip().ne('')&number(b.nursingchartvalue).isna()].copy()
            if not len(b):continue
            parsed=[score.text_gcs(v,f) for v,f in zip(b.nursingchartvalue,b[F])]
            b['decoded']=[v for v,_ in parsed];b['status']=['untestable' if bad else 'decoded' if np.isfinite(v) else 'unrecognized' for v,bad in parsed]
            parts.append(b[[ID,F,'label','label_context','nursingchartvalue','decoded','status']])
        cols=[ID,F,'label','label_context','nursingchartvalue','decoded','status'];z=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=cols)
        z.groupby(cols[1:],dropna=False).agg(observations=(ID,'size'),patients=(ID,'nunique')).reset_index().to_csv(private/'eicu_gcs_raw_text_inventory.csv',index=False)
        return [dict(database='eicu',feature_name=f,status=k,observations=len(p),patients=p[ID].nunique(),distinct_text=p.nursingchartvalue.nunique()) for (f,k),p in z.groupby([F,'status'])]


    def intervention_review(ref,score,a,db,c,private):
        """Review existing candidate files; do not infer support or duration.

        Raw labels/values and patient-level evidence remain in private_review.
        Counts in public reports are mutually nonexclusive diagnostics.
        """
        drugs,urine,vent=score.prepare_interventions(ref,a,db,c);rows=[]
        def add(source,reason,p):rows.append(dict(database=db,source_table=source,reason=reason,observations=len(p),patients=p[ID].nunique()))
        src='inputevents' if db=='mimic' else 'infusiondrug'
        add(src,'candidate_rows_after_04b_preparation',drugs)
        add(src,'explicit_weight_normalized_rate',drugs[drugs.candidate_unit.eq('mcg/kg/min')&drugs.candidate_value.notna()])
        add(src,'positive_normalized_rate',drugs[drugs.candidate_unit.eq('mcg/kg/min')&drugs.candidate_value.gt(0)])
        add(src,'unresolved_rate_or_unit',drugs[~drugs.candidate_unit.eq('mcg/kg/min')|drugs.candidate_value.isna()])
        add(src,'missing_availability_after_preparation',drugs[drugs[AV].isna()]);add(src,'missing_interval_end',drugs[drugs[score.INTEND].isna()])
        for f,p in drugs.groupby('candidate_feature'):
            add(src,'drug_'+str(f)+'_normalized',p[p.candidate_unit.eq('mcg/kg/min')&p.candidate_value.notna()])
        src='outputevents' if db=='mimic' else 'intakeoutput'
        add(src,'candidate_rows_after_04b_preparation',urine);add(src,'explicit_urine_volume',urine[urine.candidate_feature.eq('Urine_volume_candidate')&urine.candidate_unit.eq('mL')&urine.candidate_value.ge(0)])
        src='procedureevents' if db=='mimic' else 'respiratorycare'
        add(src,'invasive_candidate_rows_after_04b_preparation',vent)
        add(src,'missing_start',vent[vent.start.isna()]);add(src,'missing_end',vent[vent.stop.isna()]);add(src,'end_after_availability',vent[vent.stop.gt(vent[AV])]);add(src,'start_before_icu',vent[vent.start.lt(0)])
        add(src,'completed_interval_known_by_recording',vent[vent.start.ge(0)&vent.stop.ge(vent.start)&vent.stop.le(vent[AV])])
        # Inventory both raw partitions and keep the raw text inside secure server.
        tasks={'mimic':{'inputevents':['itemid','rateuom','statusdescription'],'outputevents':['itemid','valueuom'],'procedureevents':['itemid','statusdescription']},'eicu':{'infusiondrug':['drugname'],'intakeoutput':['celllabel','cellpath'],'respiratorycare':['airwaytype'],'respiratorycharting':['respchartvaluelabel','respchartvalue']}}[db]
        for t,keys in tasks.items():
            frames=[]
            for partition in ('ready','not_ready'):
                path=ref.locate(a.input/db/'intervention_candidates',t+('_not_ready' if partition=='not_ready' else ''))
                hdr=ref.header(path);fields=[k for k in keys if k in hdr];require(len(fields)==len(keys),f'{db}/{t}: missing raw review fields')
                p=read(ref,path,[ID,OBS,AV]+fields);p['partition']=partition;frames.append(p)
                add(t,'raw_'+partition,p);add(t,'raw_'+partition+'_unknown_clock',p[p[AV].isna()])
            z=pd.concat(frames,ignore_index=True)
            z.groupby(['partition']+keys,dropna=False).agg(observations=(ID,'size'),patients=(ID,'nunique')).reset_index().to_csv(private/f'{db}_{t}_raw_inventory.csv',index=False)
        return rows


    def run_db(a,ref,audit,biom,score,stage,db,c,elig,maps,registry,man):
        c=c.set_index(ID);private=stage/'private_review'/db;private.mkdir(parents=True,mode=0o700)
        path = ref.locate(a.biomarkers/db, 'bmi_admission')
        require(sha(path) == man['04a']['bmi_admission_sha256'][db], 'Admission BMI source changed')
        baseline = read(ref, path)
        require(baseline[ID].is_unique and set(baseline[ID]) == set(c.index)
                and baseline[ID].map(c[PID]).eq(baseline[PID]).all(), 'Admission BMI cohort mismatch')
        require(man['04a']['bmi_policy']==BMI_POLICY,'Unexpected BMI policy')
        require(sha(a.biomarkers/db/'bmi_source_metadata.json')==man['04a']['bmi_source_metadata_sha256'][db],'BMI metadata changed')
        validate_baseline_bmi(baseline,c,db,a.bmi_min,a.bmi_max)
        # Only relevant ledger components; retain native specimen keys for CBC audit.
        ledger_path=ref.locate(a.input/db,'events_versioned')
        require(sha(ledger_path)==man['04a']['input_ledger_sha256'][db],db+' ledger SHA mismatch')
        ledger=read(ref,ledger_path,[ID,F,V,OBS,AV,END,'source_table','specimen_id']);ledger=ledger[ledger[F].eq('WBC')].copy()
        scores=read(ref,ref.locate(a.scores/db,'landmark_scores'));require(not scores.duplicated([ID,'landmark_hours']).any(),'Duplicate patient-landmark score')
        require(set(scores.landmark_hours)==set(HOURS),'Score landmarks mismatch')
        ca=pd.read_csv(a.biomarkers/'04a_coverage.csv').query('database == @db').set_index(['landmark_hours',F]);cb=pd.read_csv(a.scores/'04b_coverage.csv').query('database == @db').set_index(['landmark_hours',F]);qc=pd.read_csv(a.biomarkers/'04a_landmark_qc.csv').query('database == @db').set_index('landmark_hours')
        ref_scores=None
        if db=='mimic':
            ref_scores=read(ref,ref.locate(a.input/db/'sofa_reference','landmark_sofa_reference'),[ID,'landmark_hours','SOFA_reference_rolling','SOFA_reference_first24h','reference_end_offset_minutes']);require(not ref_scores.duplicated([ID,'landmark_hours']).any(),'Duplicate reference')
            require(ref_scores.SOFA_reference_rolling.dropna().between(0,24).all() and ref_scores.SOFA_reference_first24h.dropna().between(0,24).all(),'Reference outside range')
            require(not ref_scores.loc[ref_scores.landmark_hours.lt(24),'SOFA_reference_first24h'].notna().any(),'Premature 24h reference')
        reports={k:[] for k in ('biomarker_qc','biomarker_flags','cbc_consistency','score_qc','sofa_missing_patterns','sofa_evidence','reference_sensitivity','landmark_qc','gcs_text_summary','intervention_review','reference_schema')}
        for h in HOURS:
            ids=c.loc[c._eligible_end.gt(h*60),PID];require(len(ids)==int(elig.loc[h]),'Eligibility mismatch')
            z=read(ref,ref.locate(a.biomarkers/db,f'landmark_{h:02d}'),biom.OUT);require(len(z)==int(qc.loc[h,'derived_observations']),'Biomarker observation count mismatch')
            r,flags,cbc,local=biomarker_audit(z,ledger,biom,db,h,ids,registry,man['04a']['rar_primary_hours'])
            for row in r:
                old=ca.loc[h,row[F]];require(int(old.observations)==row['observations'] and int(old.patients_available)==row['patients_available'] and int(old.eligible_patients)==len(ids),'04a coverage discrepancy')
            reports['biomarker_qc']+=r;reports['biomarker_flags']+=flags;reports['cbc_consistency']+=cbc
            if len(local):local.to_csv(private/f'biomarker_review_{h:02d}.csv.gz',index=False,compression='gzip')
            s=scores[scores.landmark_hours.eq(h)].copy();g=read(ref,ref.locate(a.scores/db,f'gcs_landmark_{h:02d}'),score.GOUT)
            sr,patterns,evidence,proxy=score_audit(s,g,ids,db,h)
            for row in sr:
                if row[F] in PARTS+['SOFA_observed','GCS_cumulative_min']:
                    old=cb.loc[h,row[F]];require(int(old.patients_available)==row['patients_available'] and int(old.eligible_patients)==len(ids),'04b coverage discrepancy')
            reports['score_qc']+=sr;reports['sofa_missing_patterns']+=patterns;reports['sofa_evidence']+=evidence
            if ref_scores is not None:
                q=ref_scores[ref_scores.landmark_hours.eq(h)];require(set(q[ID])==set(ids.index),'Reference cohort mismatch');require(q.reference_end_offset_minutes.dropna().le(h*60).all(),'Future reference hour')
                p=proxy.merge(q,on=ID,validate='one_to_one');
                for k in ('strict','zero_audit','upper_audit'):
                    reports['reference_sensitivity'].append(dict(database=db,landmark_hours=h,score_variant=k,**agreement(p[k],p.SOFA_reference_rolling)))
            reports['landmark_qc'].append(dict(database=db,landmark_hours=h,eligible_patients=len(ids),biomarker_observations=len(z),gcs_observations=len(g),score_rows=len(s),arithmetic_verified=True))
            print(f'{db} {h:02d}h audited: {len(z):,} biomarker values, {len(s):,} score rows',flush=True)
        require(len(scores)==sum(x['eligible_patients'] for x in reports['landmark_qc']),'Total score rows mismatch')
        if db=='eicu':reports['gcs_text_summary']=review_gcs(ref,audit,score,a,maps,private)
        else:
            for folder,file in [(a.input/db/'sofa_reference','hourly_sofa_reference')]:
                hdr=ref.header(ref.locate(folder,file));reports['reference_schema']=[dict(database=db,component=k,rolling_component_present=k+'_24hours' in hdr,instant_component_present=k in hdr) for k in ORG]
        reports['intervention_review']=intervention_review(ref,score,a,db,c,private)
        return reports



    def run(a, ref, audit, harm, biom, score, comm, rank, size):
        stage=None;setup=None
        scripts = a.scripts
        if rank==0:
            try:
                paths={k:d/(k+'_manifest.json') for k,d in [('02',a.events),('02a',a.audit),('03b',a.harmonized),('03d',a.input),('04a',a.biomarkers),('04b',a.scores)]};man={k:json.loads(v.read_text()) for k,v in paths.items()};hashes={k:sha(v) for k,v in paths.items()}
                require(all(m['complete'] for m in man.values()),'Incomplete upstream stage');require(man['02']['horizon_hours']==48 and all(man[k]['landmarks_hours']==HOURS for k in man if k!='02'),'Landmark/horizon mismatch')
                for k in scripts:require(sha(scripts[k])==man[k]['script_sha256'],f'{k} script SHA mismatch')
                for k,v in man['04b']['upstream_manifest_sha256'].items():require(hashes[k]==v,'04b lineage mismatch '+k)
                for k in ('02','02a','03d'):require(man['04a']['stage'+k+'_manifest_sha256']==hashes[k],'04a lineage mismatch '+k)
                reg=a.input/'03d_feature_registry.csv';require(sha(reg)==man['04a']['input_registry_sha256'],'Registry hash mismatch');r=pd.read_csv(reg);require(r.original_common.sum()==74 and r.common_point_mapping.sum()==93 and not r[F].duplicated().any(),'Expected 74/93 registry')
                for folder,k in [(a.biomarkers,'04a'),(a.scores,'04b')]:require(sha(folder/f'{k}_upstream_feature_registry.csv')==sha(reg),'Copied registry mismatch')
                registry=pd.read_csv(a.biomarkers/'04a_biomarker_registry.csv').set_index(F).target_unit.to_dict();require(registry==biom.DERIVED,'Biomarker units mismatch')
                maps=pd.read_csv(a.input/'03d_applied_mappings.csv',dtype=str,keep_default_na=False);require(len(maps)==530 and not maps.mapping_id.duplicated().any(),'Mapping registry mismatch')
                el=pd.read_csv(a.audit/'02a_landmark_eligibility.csv');el=el[el.landmark_hours.isin(HOURS)];require(len(el)==32 and not el.duplicated(['database','landmark_hours']).any(),'Eligibility table mismatch')
                for db in DBS:require(int(el.loc[el.database.eq(db),'eligible_strict_observation_bound'].sum())==man['04b']['expected_rows'][db],'Expected rows mismatch')
                a.output=a.output.resolve();require(not a.output.exists(),'Output already exists');a.output.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.04c_',dir=a.output.parent));(stage/'private_review').mkdir(mode=0o700)
                with tempfile.TemporaryDirectory(dir=stage) as tmp:
                    tmp=Path(tmp);[(tmp/db).mkdir() for db in DBS];aa=SimpleNamespace(input=a.events,cohorts=a.cohorts,mimic_root=a.mimic_root,eicu_root=a.eicu_root,chunksize=a.chunksize);cohorts,_=harm.prepare_cohorts(ref,aa,man['02'],tmp)
                setup=(None,stage,man,hashes,cohorts,el,maps,registry)
            except Exception:
                if stage:shutil.rmtree(stage,ignore_errors=True)
                setup=(traceback.format_exc(),None,None,None,None,None,None,None)
        if comm:setup=comm.bcast(setup,root=0)
        err,stage,man,hashes,cohorts,el,maps,registry=setup
        if err:raise RuntimeError(err)
        results=[];errors=[]
        for i,db in enumerate(DBS):
            if i%size!=rank:continue
            try:results.append(run_db(a,ref,audit,biom,score,stage,db,cohorts[db],el[el.database.eq(db)].set_index('landmark_hours').eligible_strict_observation_bound,maps,registry,man))
            except Exception:errors.append(db+': '+traceback.format_exc())
        gathered=comm.gather((results,errors),root=0) if comm else [(results,errors)];err=None
        if rank==0:
            try:
                require(not any(e for _,e in gathered),'\n'.join(e for _,es in gathered for e in es));rr=[r for rs,_ in gathered for r in rs];require(len(rr)==2,'Missing database')
                empty_headers={'biomarker_flags':['database','landmark_hours',F,'reason','observations','patients'],'cbc_consistency':['database','landmark_hours',F,'method','observations','wbc_matched','count_above_wbc','sum_above_wbc','patients_flagged'],'gcs_text_summary':['database',F,'status','observations','patients','distinct_text']}
                for k in rr[0]:
                    d=pd.DataFrame([x for r in rr for x in r[k]]);
                    if d.empty and k in empty_headers:d=pd.DataFrame(columns=empty_headers[k])
                    d.to_csv(stage/f'04c_{k}.csv',index=False)
                pd.DataFrame([dict(feature_name=f,review_min=lo,review_max=hi,action='flag_only') for f,(lo,hi) in LIMITS.items()]).to_csv(stage/'04c_review_thresholds.csv',index=False)
                manifest=dict(complete=True,stage='04c',script_sha256=sha(Path(__file__)),upstream_manifest_sha256=hashes,mpi_ranks=size,landmarks_hours=HOURS,expanded_common=93,expected_rows=man['04b']['expected_rows'],notes=['Read-only audit; no corrected events, no imputation, no patient exclusion.','Review thresholds are provisional diagnostic flags only. Counts across cumulative landmarks are repeated snapshots.','SOFA missing-zero and missing-only upper sums are audit-only; incomplete intervention evidence can bias observed components too.','Private_review contains restricted data: never transfer automatically. Only top-level CSV/JSON are aggregate reports.','No proof of specimen identity in eICU. No inference of active support or dose duration from text inventory.']);(stage/'04c_manifest.json').write_text(json.dumps(manifest,indent=2));require(not a.output.exists(),'Output already exists');stage.rename(a.output);print('Completed:',a.output,flush=True)
            except Exception:err=traceback.format_exc();shutil.rmtree(stage,ignore_errors=True)
        if comm:err=comm.bcast(err,root=0)
        if err:raise RuntimeError(err)

    return SimpleNamespace(**{k:v for k,v in locals().items() if not k.startswith("_")})

# ===== 04d: 04d_finalize_p6_derived_features(1).py =====
def _stage04d_namespace():
    ID='p6_stay_id'; PID='p6_patient_id'; OBS='p6_event_offset_minutes'; AV='p6_available_offset_minutes'
    F='feature_name'; V='value'; UNIT='target_unit'; SRC='source_table'; END='valid_until_minutes'
    ART='arterial_confirmed_available_minutes'; H='landmark_hours'; HOURS=list(range(3,49,3)); DBS=('mimic','eicu')
    PARTS=['SOFA_'+s for s in ('respiration','coagulation','liver','cardiovascular','cns','renal')]
    SCRIPTS={'02':'02_extract_p6_events.py','02a':'02a_audit_extracted_events.py','03b':'03b_harmonize_p6_events.py','03d':'03d_finalize_harmonized_events.py','04a':'04a_compute_p6_biomarkers.py','04b':'04b_compute_p6_scores_v2.py','04c':'04c_audit_p6_derived_features.py'}


    def require(ok,msg):
        if not ok: raise ValueError(msg)


    def sha(path):
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()


    def mod(path,name):
        s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


    def num(x):return pd.to_numeric(x,errors='coerce').astype(float)


    def finite(x):return np.isfinite(x)


    def validate_ids(z,c):
        require(z[ID].map(c[PID]).eq(z[PID]).fillna(False).all(),'Patient/stay mismatch')


    def clean_biomarkers(z,biom,a):
        """No winsorisation. Retain all flags; quarantine only explicit rules.
        Raw BMI ingredients and pressures in 03d are not edited. A zero pulse
        pressure may reflect a real nonpulsatile state, but is not a valid input
        to this ePWV proxy; exclude that pair from both derived representations.
        """
        z=z.copy();v=num(z[V]);x=num(z.component_a_value);y=num(z.component_b_value);f=z[F]
        reasons=pd.Series('',index=z.index,dtype='string')
        pressure=f.str.startswith(('PP_','ePWV_'))
        reasons.loc[pressure&x.le(y)]='nonpositive_pulse_pressure'
        reject=reasons.ne('')
        high=pressure&x.sub(y).gt(200)&~reject
        q=z.loc[reject].assign(review_reason=reasons[reject]);good=z.loc[~reject].copy()
        review=z.loc[high].assign(review_reason='pressure_review_only')
        # Recalculate from retained components; no replacement of source pressure.
        m=good[F].str.startswith('ePWV_'); recalculated=biom.epwv(num(good.loc[m,'age_used']),num(good.loc[m,'component_a_value']),num(good.loc[m,'component_b_value']))
        require(np.isclose(recalculated,num(good.loc[m,V]),rtol=1e-10,atol=1e-10).all(),'ePWV arithmetic mismatch')
        good.loc[m,V]=recalculated
        return good,q,review


    def convert_drugs(d,weights,base,a):
        """Normalize explicit units, with chronological weight lookup. No guessed
        concentrations; mg/kg/min requires independent same-row consistency.
        eICU entry clock is a point-dose proxy, not duration evidence.
        """
        d=d.copy().reset_index(drop=True);d['_row']=np.arange(len(d));d[AV]=num(d[OBS]);d[OBS]=num(d[OBS]);
        unit=d.drugname.astype('string').str.extract(r'\(([^()]*)\)\s*$',expand=False).str.lower().str.strip().fillna('');d['native_unit']=unit
        rate=num(d.drugrate);w=num(d.patientweight);w=w.where(w.between(a.drug_weight_min,a.drug_weight_max));d['weight_used']=w;d['weight_basis']=np.where(w.notna(),'same_row','missing')
        # As-of weight must be observed AND available before the infusion entry.
        # Versioned weights are resolved at each entry, not at a later landmark.
        ww=weights[weights[V].between(a.drug_weight_min,a.drug_weight_max)].copy(); ww=ww.sort_values([OBS,AV],ascending=False)
        by={k:g for k,g in ww.groupby(ID,sort=False)};baseline=base.set_index(ID)['Weight_admission_kg']
        for i in d.index[w.isna()&unit.isin(['mcg/min','mg/min'])]:
            sid=d.at[i,ID]; t=d.at[i,OBS];g=by.get(sid)
            if g is not None:
                q=g[g[OBS].le(t)&g[AV].le(t)&(g[END].isna()|g[END].gt(t))]
                if len(q):
                    q=q[q[OBS].eq(q[OBS].max())];vals=q[V];
                    if vals.max()-vals.min()<=1:
                        d.at[i,'weight_used']=vals.median();d.at[i,'weight_basis']='prior_available_weight';continue
            b=baseline.get(sid,np.nan)
            if pd.notna(b) and a.drug_weight_min<=b<=a.drug_weight_max:
                d.at[i,'weight_used']=b;d.at[i,'weight_basis']='admission_assumed'
        w=num(d.weight_used); valid=finite(rate)&rate.ge(0)
        out=pd.Series(np.nan,index=d.index,dtype=float);method=pd.Series('unresolved_unit',index=d.index,dtype='string')
        m=unit.eq('mcg/kg/min')&valid;out[m]=rate[m];method[m]='explicit_normalized'
        m=unit.isin(['mcg/min','mg/min'])&valid&w.notna();out[m]=rate[m]*np.where(unit[m].eq('mg/min'),1000.,1.)/w[m];method[m]='mass_rate_divided_by_weight'
        method[unit.isin(['mcg/min','mg/min'])&w.isna()]='missing_weight'
        # DrugAmount generally mg, volumeOfFluid mL, infusionRate mL/hr per eICU docs.
        # Use these fields as a consistency check, not an assumed concentration.
        amount=num(d.drugamount);volume=num(d.volumeoffluid);flow=num(d.infusionrate)
        implied=flow*amount*1000/(60*volume*w); evidence=amount.gt(0)&volume.gt(0)&flow.ge(0)&w.gt(0)&finite(implied)
        m=unit.eq('mg/kg/min')&valid;proposed=rate*1000
        ok=m&evidence&np.isclose(proposed,implied,rtol=.20,atol=.001)
        out[ok]=proposed[ok];method[m]='mg_per_kg_requires_concordance';method[ok]='mg_per_kg_confirmed'
        # A recorded zero in a known mass-rate unit means zero at this point only.
        zero=valid&rate.eq(0)&unit.isin(['mcg/kg/min','mg/kg/min','mcg/min','mg/min']);out[zero]=0;method[zero]='explicit_zero'
        method[unit.eq('ml/hr')]='unknown_concentration';method[~valid]='missing_or_invalid_rate'
        d['candidate_value']=out;d['candidate_unit']=np.where(out.notna(),'mcg/kg/min','');d['conversion_method']=method
        d['positive_rate_unresolved']=valid&rate.gt(0)&out.isna()
        d['dose_duration_verified']=False
        return d


    # Explicit structured labels from the audited eICU inventory. Non-invasive
    # support is tracked but not counted as invasive in the primary MIMIC-like proxy.
    MODES={('mechanical ventilator mode','ac/cmv'):'mechanical_mode',('ventilator support mode','cmv'):'mechanical_mode',('oxygen delivery method','mechanical ventilator'):'mechanical_mode',('bipap delivery mode','facial bipap mask'):'noninvasive',('non-invasive ventilation mode','s/t'):'noninvasive',('oxygen delivery method','cpap'):'noninvasive',('oxygen delivery method','nasal cannula'):'no_mechanical_mode',('non-invasive ventilation mode','nasal cannula'):'no_mechanical_mode',('oxygen delivery method','venturi mask'):'no_mechanical_mode',('oxygen delivery method','room air'):'no_mechanical_mode'}


    def prepare_modes(raw):
        x=raw.copy();x['mode']=[MODES.get((str(k).strip().lower(),str(v).strip().lower()),'unknown') for k,v in zip(x.respchartvaluelabel,x.respchartvalue)];return x[x['mode'].ne('unknown')&x.partition.eq('ready')&x[AV].ge(x[OBS])].copy()


    def pf_pairs(score,g,t,tol):
        """Same pairing policy as 04b v2, retaining the gas measurement time."""
        gas=score.window(g[g[F].eq('pO2_blood')&g[ART].le(t)&g[V].gt(0)],t)
        fio=g[g[F].eq('FiO2')&g[V].between(20,100)&g[OBS].ge(0)]
        empty=pd.DataFrame({ID:pd.Series(dtype='string'),OBS:pd.Series(dtype=float),'pf':pd.Series(dtype=float)})
        if gas.empty or fio.empty:return empty
        q=fio.groupby([ID,OBS]).agg(n=(V,'nunique'),fio=(V,'first')).reset_index();q=q[q.n.eq(1)].drop(columns='n').rename(columns={OBS:'fio_time'})
        if q.empty:return empty
        p=pd.merge_asof(gas[[ID,OBS,V,'specimen_id',SRC]].sort_values(OBS),q.sort_values('fio_time'),left_on=OBS,right_on='fio_time',by=ID,direction='backward',tolerance=float(tol))
        sp=fio[fio.specimen_id.ne('')&fio[SRC].eq('labevents')].groupby([ID,'specimen_id',OBS]).agg(n=(V,'nunique'),same=(V,'first')).reset_index();sp=sp[sp.n.eq(1)].drop(columns='n')
        if len(sp):
            p=p.merge(sp,on=[ID,'specimen_id',OBS],how='left',validate='many_to_one');m=p['same'].notna()&p[SRC].eq('labevents');p.loc[m,'fio']=p.loc[m,'same']
        p=p[p.fio.notna()].copy();p['pf']=p[V]/(p.fio/100);return p[[ID,OBS,'pf']].reset_index(drop=True)


    def support(p,vent,modes,t,tol):
        """Completed intervals may start before ICU. Never use future endtimes.
        Mechanical mode alone is a proxy, not proof of invasive ventilation.
        Combine with contemporary ETT evidence for the conservative candidate;
        retain a broader mechanical-mode sensitivity. Latest conflicting state
        is unknown; do not carry observations indefinitely.
        """
        p=p.copy().reset_index(drop=True);p['documented_interval']=False;p['mode_proxy']=False;p['mode_with_airway']=False;p['noninvasive']=False
        v=vent[vent[AV].le(t)&vent['airway_positive']&vent.start.le(vent.stop)&vent.stop.le(vent[AV])&vent.stop.le(t)].copy()
        m=modes[modes[AV].le(t)&modes[OBS].le(t)].copy()
        # Airway status is positive evidence only if recent, recorded no later than gas;
        # pre-ICU start does not by itself establish active ventilation at gas time.
        airway=vent[vent[AV].le(t)].copy()
        vg={k:g for k,g in v.groupby(ID)};mg={k:g for k,g in m.groupby(ID)};ag={k:g for k,g in airway.groupby(ID)}
        for i,sid,tm,pf in p[[ID,OBS,'pf']].itertuples():
            iv=vg.get(sid); state=mg.get(sid); ar=ag.get(sid)
            interval=iv is not None and (iv.start.le(tm)&iv.stop.ge(tm)).any()
            st=None
            if state is not None:
                x=state[state[OBS].between(tm-tol,tm)]
                if len(x):
                    x=x[x[OBS].eq(x[OBS].max())];st=x['mode'].iloc[0] if x['mode'].nunique()==1 else 'conflict'
            ar_state=None
            if ar is not None:
                x=ar[ar[OBS].between(tm-tol,tm)]
                if len(x):
                    x=x[x[OBS].eq(x[OBS].max())]
                    # Never consult an interval end later than its entry clock.
                    ended=x.stop.le(x[AV])&x.stop.lt(tm)
                    positive=x.airway_positive&x.start.le(x[OBS])&~ended
                    if positive.all(): ar_state='positive'
                    elif (~x.airway_positive).all(): ar_state='negative'
                    else: ar_state='uncertain'
            if st in ('noninvasive','no_mechanical_mode','conflict') or ar_state=='negative':
                p.at[i,'noninvasive']=st=='noninvasive';continue
            p.at[i,'documented_interval']=interval
            if st=='mechanical_mode':
                p.at[i,'mode_proxy']=True
                p.at[i,'mode_with_airway']=ar_state=='positive'
        p['invasive']=p.documented_interval|p.mode_with_airway
        return p


    def revised_eicu(score,g,drugs,vent,modes,s,h,a):
        t=h*60;idx=pd.Index(s[ID],name=ID);x=g[score.active(g,t)&g[ID].isin(idx)];p=support(pf_pairs(score,x,t,a.fio2_minutes),vent,modes,t,a.support_minutes)
        grade=score.grades(p.pf,[400,300],True);broad=grade.copy()
        for mask,out in [(p.invasive,grade),(p.invasive|p.mode_proxy,broad)]:
            out.loc[mask&p.pf.lt(200)]=3;out.loc[mask&p.pf.lt(100)]=4
        p['grade']=grade;p['broad_grade']=broad
        s=s.set_index(ID);s['SOFA_respiration']=p.groupby(ID).grade.max();s['SOFA_respiration_mode_sensitivity']=p.groupby(ID).broad_grade.max();s['PF_pairs']=p.groupby(ID).size().reindex(idx,fill_value=0);s['PF_invasive_pairs']=p[p.invasive].groupby(ID).size().reindex(idx,fill_value=0);s['PF_mechanical_mode_pairs']=p[p.mode_proxy].groupby(ID).size().reindex(idx,fill_value=0);s['respiratory_support_uncertain']=p[p.pf.lt(200)&~p.invasive].groupby(ID).size().reindex(idx,fill_value=0).gt(0)
        dose=score.drug_scores(drugs,t,'eicu').reindex(idx);s['vasopressor_grade_observed']=dose;s['SOFA_cardiovascular']=score.max2(score.grades(s.MAP_min,[70],True),dose)
        w=score.window(drugs[drugs[AV].le(t)],t);s['vasopressor_unresolved_positive']=w[w.positive_rate_unresolved].groupby(ID).size().reindex(idx,fill_value=0).gt(0);s['vasopressor_point_dose_only']=dose.notna()
        return s.reset_index()


    def finalize_scores(s):
        n=s[PARTS].notna().sum(axis=1);s['SOFA_components_available']=n;s['SOFA_observed']=s[PARTS].sum(axis=1,min_count=6);s['SOFA_observed_partial_sum']=s[PARTS].sum(axis=1,min_count=1)
        s['SOFA']=s.SOFA_observed_partial_sum # Missing-zero proxy; all-missing remains NaN.
        s['SOFA_mode_sensitivity']=s[[k for k in PARTS if k!='SOFA_respiration']+['SOFA_respiration_mode_sensitivity']].sum(axis=1,min_count=1)
        require(s.SOFA.dropna().between(0,24).all(),'SOFA range violation');return s


    def run_db(a,ref,audit,biom,score,qc,stage,db,c,elig,man):
        c=c.set_index(ID);out=stage/db;out.mkdir();(out/'biomarkers').mkdir();private=out/'private_review';private.mkdir(mode=0o700)
        bmi_path = ref.locate(a.biomarkers/db, 'bmi_admission')
        require(sha(bmi_path) == man['04a']['bmi_admission_sha256'][db], 'Admission BMI source changed')
        baseline = qc.read(ref, bmi_path)
        validate_ids(baseline, c)
        require(baseline[ID].is_unique and set(baseline[ID]) == set(c.index), 'Admission BMI keys')
        bmi = num(baseline.BMI_admission)
        valid = bmi.between(a.bmi_min, a.bmi_max)
        baseline['BMI_admission'] = bmi.where(valid)
        # Explicit semantic aliases; legacy BMI_admission retained for downstream compatibility.
        baseline['Height_baseline_cm']=baseline.height
        baseline['Weight_baseline_kg']=baseline.weight
        baseline['BMI_baseline']=baseline.BMI_admission
        baseline['bmi_review'] = np.select(
            [bmi.isna(), bmi.notna() & ~valid, valid & ~bmi.between(10,80)],
            ['missing_input', 'quarantined', 'review_only'], default='accepted')
        ref.save(baseline, out/'bmi_admission', a.format)
        prev=qc.read(ref,ref.locate(a.scores/db,'landmark_scores'));validate_ids(prev,c);require(not prev.duplicated([ID,H]).any(),'Duplicate score row')
        ledger=ref.locate(a.input/db,'events_versioned');require(sha(ledger)==man['04a']['input_ledger_sha256'][db],'Ledger hash mismatch')
        reg=pd.read_csv(a.input/'03d_feature_registry.csv'); require(reg.common_point_mapping.sum()==93,'Registry mismatch')
        drug_report=[]; evidence=[];coverage=[];bio_report=[];flags=[];comp=[];all_s=[]
        if db=='eicu':
            g=score.read(ref,ledger,a.chunksize,score.COLS);g=g[g[F].isin(['pO2_blood','FiO2','Weight'])].copy()
            for k in (OBS,AV,END,ART,V):g[k]=num(g[k])
            validate_ids(g,c);require(g[OBS].ge(0).all() and g[AV].ge(g[OBS]).all() and g[AV].le(g[ID].map(c._cutoff)).all(),'Ledger clocks')
            base=qc.read(ref,ref.locate(a.input/db,'baseline_candidates'),[ID,PID,'Weight_admission_kg']);validate_ids(base,c);require(not base[ID].duplicated().any(),'Duplicate baseline')
            drugs=score.candidates(ref,a,db,'infusiondrug',[ID,PID,OBS,AV,'candidate_feature','candidate_unit','candidate_value','drugname','drugrate','patientweight','drugamount','volumeoffluid','infusionrate'])
            validate_ids(drugs,c);drugs=drugs[num(drugs[OBS]).between(0,drugs[ID].map(c._cutoff))].copy();drugs=convert_drugs(drugs,g[g[F].eq('Weight')],base,a)
            for (u,m),p in drugs.groupby(['native_unit','conversion_method'],dropna=False):drug_report.append(dict(database=db,unit=u,method=m,observations=len(p),positive_normalized=int(p.candidate_value.gt(0).sum()),zero_normalized=int(p.candidate_value.eq(0).sum()),patients=p[ID].nunique()))
            ref.save(drugs.drop(columns='_row'),private/'dose_evidence',a.format)
            vent=score.candidates(ref,a,db,'respiratorycare',[ID,PID,OBS,AV,'airwaytype','ventstartoffset','ventendoffset']);validate_ids(vent,c)
            vent[OBS]=num(vent[OBS]);vent[AV]=vent[OBS];vent['start']=num(vent.ventstartoffset);vent['stop']=num(vent.ventendoffset)
            airway=vent.airwaytype.str.strip().str.lower();vent['airway_positive']=airway.isin(['oral ett','nasal ett','endotracheal tube','ett','tracheostomy']);vent=vent[(vent.airway_positive|airway.eq('no artificial airway'))&vent[OBS].between(0,vent[ID].map(c._cutoff))].copy()
            raw=score.candidates(ref,a,db,'respiratorycharting',[ID,PID,OBS,AV,'respchartvaluelabel','respchartvalue']);validate_ids(raw,c)
            for k in (OBS,AV):raw[k]=num(raw[k])
            raw=raw[raw[OBS].between(0,raw[ID].map(c._cutoff))&raw[AV].le(raw[ID].map(c._cutoff))];modes=prepare_modes(raw)
        else:
            reference=qc.read(ref,ref.locate(a.input/db/'sofa_reference','landmark_sofa_reference'),[ID,H,'SOFA_reference_rolling']);require(not reference.duplicated([ID,H]).any(),'Duplicate reference')
        for h in HOURS:
            ids=c.index[c._eligible_end.gt(h*60)];s=prev[prev[H].eq(h)].copy();require(len(ids)==int(elig.loc[h]) and set(s[ID])==set(ids),'Eligibility mismatch')
            old=s[[ID,'SOFA_observed_partial_sum','SOFA_respiration','SOFA_cardiovascular']].copy().set_index(ID)
            if db=='eicu':s=revised_eicu(score,g,drugs,vent,modes,s,h,a)
            else:
                s['SOFA_respiration_mode_sensitivity']=s.SOFA_respiration;s['PF_mechanical_mode_pairs']=0;s['vasopressor_unresolved_positive']=pd.Series(pd.NA,index=s.index,dtype='boolean');s['vasopressor_point_dose_only']=False
            s=finalize_scores(s);all_s.append(s)
            z=qc.read(ref,ref.locate(a.biomarkers/db,f'landmark_{h:02d}'));validate_ids(z,c);require(z[ID].isin(ids).all() and z[H].eq(h).all(),'Biomarker keys');require(z[AV].le(h*60).all() and z[OBS].le(h*60).all(),'Biomarker clocks')
            good,bad,review=clean_biomarkers(z,biom,a);require(len(good)+len(bad)==len(z),'Biomarker reconciliation')
            ref.save(good,out/'biomarkers'/f'landmark_{h:02d}',a.format)
            if len(bad):ref.save(bad,private/f'rejected_{h:02d}',a.format)
            if len(review):ref.save(review,private/f'review_{h:02d}',a.format)
            for p,action in [(bad,'quarantine'),(review,'flag_only')]:
                for (f,r),x in p.groupby([F,'review_reason']):flags.append(dict(database=db,landmark_hours=h,feature_name=f,reason=r,action=action,observations=len(x),patients=x[ID].nunique()))
            for f in biom.DERIVED:
                x=z[z[F].eq(f)];y=good[good[F].eq(f)];bio_report.append(dict(database=db,landmark_hours=h,feature_name=f,eligible_patients=len(ids),before_observations=len(x),after_observations=len(y),before_patients=x[ID].nunique(),after_patients=y[ID].nunique(),**qc.stats(y[V])))
            for f in PARTS+['SOFA','SOFA_observed','SOFA_mode_sensitivity','GCS_cumulative_min']:
                x=s[f];coverage.append(dict(database=db,landmark_hours=h,feature_name=f,eligible_patients=len(ids),patients_available=int(x.notna().sum()),**qc.stats(x)))
            ev=dict(database=db,landmark_hours=h,eligible_patients=len(ids),patients_with_pafi=int(s.PF_pairs.gt(0).sum()),patients_with_invasive_pafi=int(s.PF_invasive_pairs.gt(0).sum()),patients_with_mechanical_mode=int(s.PF_mechanical_mode_pairs.gt(0).sum()),patients_with_unknown_support_low_pafi=int(s.respiratory_support_uncertain.sum()),patients_with_dose_evidence=int(s.vasopressor_grade_observed.notna().sum()),patients_unresolved_positive_rate=int(s.vasopressor_unresolved_positive.eq(True).sum()) if db=='eicu' else np.nan)
            for f in ['SOFA_respiration','SOFA_cardiovascular']:
                x=s.set_index(ID)[f];y=old[f].reindex(x.index);ev[f+'_changed']=int((~np.isclose(x,y,equal_nan=True)).sum())
            evidence.append(ev)
            if db=='mimic':
                r=s[[ID,H,'SOFA','SOFA_observed']].merge(reference[reference[H].eq(h)],on=[ID,H],validate='one_to_one');require(len(r)==len(s),'Reference row mismatch')
                for f in ['SOFA','SOFA_observed']:comp.append(dict(database=db,landmark_hours=h,variant=f,**qc.agreement(r[f],r.SOFA_reference_rolling)))
            print(f'{db} {h:02d}h: {len(ids)} eligible; {len(bad)} quarantined derived rows; {s.SOFA.notna().sum()} SOFA proxies',flush=True)
        all_s=pd.concat(all_s,ignore_index=True);require(len(all_s)==int(man['04b']['expected_rows'][db]),'Total rows mismatch')
        all_s=attach_stroke_type(all_s,c)
        ref.save(all_s,out/'landmark_scores',a.format)
        bmi_summary = dict(database=db, cohort_stays=len(baseline),
                           available=int(baseline.BMI_admission.notna().sum()),
                           missing_height=int(baseline.height.isna().sum()),
                           missing_weight=int(baseline.weight.isna().sum()),
                           quarantined=int(baseline.bmi_review.eq('quarantined').sum()),
                           causal_reference_available=int(baseline.BMI_causal_reference.notna().sum()),
                           retrospective_bmi_count=int((baseline.BMI_admission.notna()&baseline.height_source.eq('early_chart_late_store')).sum()))
        return dict(bmi_admission_coverage=[bmi_summary],biomarker_coverage=bio_report,biomarker_review=flags,score_coverage=coverage,intervention_evidence=evidence,drug_conversion=drug_report,reference_comparison=comp)


    METHODS={'SOFA':'Sum of observed organ grades, missing grades treated as zero; all-missing stays missing. Candidate proxy, not validated conventional SOFA. Separate observed and broad-mode sensitivity. Early lookback <24h is truncated.','GCS':'Copy unchanged 04b v2 landmark aggregates.','mimic':'Keep 04b v2 organ grades unchanged; reference for audit only.','eicu_drugs':'Use entry clock, no inferred duration. Explicit dose or chronological weight, admission assumed fallback; mg/kg/min positive needs 20% agreement with independently calculated same-row infusion rate/concentration. Unknown concentration or units unresolved.','eicu_respiration':'Confirmed arterial gas, prior measured FiO2, explicit modes; completed known intervals can start before ICU. Mechanical mode plus recent airway evidence supports invasive proxy; broad mode sensitivity separate. No mean airway pressure alone, no future entry, no NIV as invasive.','biomarkers':'BMI provisional extreme quarantine only; 10–80 review range flag. Nonpositive pulse pressure excludes PP and ePWV pair; original raw pressure retained. No winsorisation. Other biomarker values unchanged.','predictors':'No drug, ventilation, QC flag, or reference score selected as predictor by this stage. Final selection at stage 05 after audit.'}



    def run(a, ref, audit, harm, biom, score, qc, comm, rank, size):
        stage=None;setup=None
        scripts = a.scripts
        if rank==0:
            try:
                paths={k:d/(k+'_manifest.json') for k,d in [('02',a.events),('02a',a.audit),('03b',a.harmonized),('03d',a.input),('04a',a.biomarkers),('04b',a.scores),('04c',a.derived_audit)]};man={k:json.loads(v.read_text()) for k,v in paths.items()};hashes={k:sha(v) for k,v in paths.items()}
                require(all(m['complete'] for m in man.values()),'Incomplete upstream stage');require(man['02']['horizon_hours']==48 and all(man[k]['landmarks_hours']==HOURS for k in man if k!='02'),'Landmark/horizon mismatch')
                for k,sp in scripts.items():require(sha(sp)==man[k]['script_sha256'],f'{k} script SHA mismatch')
                for k in ('04b','04c'):
                    for src,digest in man[k]['upstream_manifest_sha256'].items():require(hashes[src]==digest,f'{k} lineage mismatch: {src}')
                require(man['04a']['rar_primary_hours']==3 and man['04b']['fio2_tolerance_minutes']==a.fio2_minutes,'RAR or FiO2 primary rule mismatch')
                reg=a.input/'03d_feature_registry.csv';require(sha(reg)==man['04a']['input_registry_sha256'],'Registry hash mismatch');r=pd.read_csv(reg);require(r.original_common.sum()==74 and r.common_point_mapping.sum()==93 and not r[F].duplicated().any(),'Registry mismatch')
                el=pd.read_csv(a.audit/'02a_landmark_eligibility.csv');el=el[el[H].isin(HOURS)];require(len(el)==32 and not el.duplicated(['database',H]).any(),'Invalid eligibility table')
                for db in DBS:require(int(el.loc[el.database.eq(db),'eligible_strict_observation_bound'].sum())==man['04b']['expected_rows'][db]==man['04c']['expected_rows'][db],'Expected rows mismatch')
                a.output=a.output.resolve();require(not a.output.exists(),'Output already exists');a.output.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.04d_',dir=a.output.parent));
                with tempfile.TemporaryDirectory(dir=stage) as tmp:
                    tmp=Path(tmp);[(tmp/db).mkdir() for db in DBS];aa=SimpleNamespace(input=a.events,cohorts=a.cohorts,mimic_root=a.mimic_root,eicu_root=a.eicu_root,chunksize=a.chunksize);cohorts,_=harm.prepare_cohorts(ref,aa,man['02'],tmp)
                shutil.copy2(reg,stage/'04d_upstream_feature_registry.csv');shutil.copy2(a.biomarkers/'04a_biomarker_registry.csv',stage/'04d_biomarker_registry.csv');setup=(None,stage,man,hashes,cohorts,el)
            except Exception:
                if stage:shutil.rmtree(stage,ignore_errors=True)
                setup=(traceback.format_exc(),None,None,None,None,None)
        if comm:setup=comm.bcast(setup,root=0)
        err,stage,man,hashes,cohorts,el=setup
        if err:raise RuntimeError(err)
        results=[];errors=[]
        for i,db in enumerate(DBS):
            if i%size!=rank:continue
            try:results.append(run_db(a,ref,audit,biom,score,qc,stage,db,cohorts[db],el[el.database.eq(db)].set_index(H).eligible_strict_observation_bound,man))
            except Exception:errors.append(db+': '+traceback.format_exc())
        gathered=comm.gather((results,errors),root=0) if comm else [(results,errors)];err=None
        if rank==0:
            try:
                require(not any(e for _,e in gathered),'\n'.join(e for _,es in gathered for e in es));rr=[r for rs,_ in gathered for r in rs];require(len(rr)==2,'Missing database')
                for k in rr[0]:
                    d=pd.DataFrame([x for r in rr for x in r[k]]);
                    if d.empty and k=='biomarker_review':d=pd.DataFrame(columns=['database',H,F,'reason','action','observations','patients'])
                    d.to_csv(stage/f'04d_{k}.csv',index=False)
                opts={k:getattr(a,k) for k in ('fio2_minutes','support_minutes','bmi_min','bmi_max','drug_weight_min','drug_weight_max','format')}
                (stage/'04d_methods.json').write_text(json.dumps({**METHODS,**opts,'BMI_policy':BMI_POLICY_DESCRIPTION},indent=2));manifest=dict(complete=True,stage='04d',script_sha256=sha(Path(__file__)),upstream_manifest_sha256=hashes,mpi_ranks=size,landmarks_hours=HOURS,expanded_common=93,bmi_admission_sha256={db:sha(ref.locate(stage/db,'bmi_admission')) for db in DBS},expected_rows=man['04b']['expected_rows'],provisional=True,bmi_policy=BMI_POLICY,bmi_policy_description=BMI_POLICY_DESCRIPTION,**opts);(stage/'04d_manifest.json').write_text(json.dumps(manifest,indent=2));require(not a.output.exists(),'Output already exists');stage.rename(a.output);print('Completed:',a.output,flush=True)
            except Exception:err=traceback.format_exc();shutil.rmtree(stage,ignore_errors=True)
        if comm:err=comm.bcast(err,root=0)
        if err:raise RuntimeError(err)

    return SimpleNamespace(**{k:v for k,v in locals().items() if not k.startswith("_")})

BIOMARKERS = _stage04a_namespace()
SCORES = _stage04b_namespace()
QUALITY = _stage04c_namespace()
FINALIZE = _stage04d_namespace()
# Public helpers for Stage 05. No legacy Stage 04 files required.
recover_eicu = SCORES.recover_eicu
read = SCORES.read
text_gcs = SCORES.text_gcs
GCS = SCORES.GCS
GOUT = SCORES.GOUT
COLS = SCORES.COLS
DERIVED = BIOMARKERS.DERIVED
HOURS = BIOMARKERS.HOURS
DBS = BIOMARKERS.DBS
ID, PID = BIOMARKERS.ID, BIOMARKERS.PID
sha = BIOMARKERS.sha


def load_stage03(path):
    spec = importlib.util.spec_from_file_location('p6_integrated_stage03', path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for key in ('load_stage02', 'prepare_cohorts', 'HARMONIZE'):
        if not hasattr(m,key): raise ValueError(f'Integrated Stage 03 required: {key}')
    return m


def validate_upstream(a, ref):
    paths = {'02':a.events/'02_manifest.json','02a':a.audit/'02a_manifest.json',
             '03a':a.input/'03a_dictionary'/'03a_manifest.json',
             '03b':a.harmonized/'03b_manifest.json','03c':a.input/'03c_audit'/'03c_manifest.json',
             '03d':a.input/'03d_manifest.json'}
    m = {k:json.loads(p.read_text()) for k,p in paths.items()}
    h = {k:sha(p) for k,p in paths.items()}
    summary_path = a.input/'03_run_summary.json'
    s = json.loads(summary_path.read_text())
    def require(ok,msg):
        if not ok: raise ValueError(msg)
    require(s['complete'] and all(x['complete'] for x in m.values()), 'Incomplete upstream run')
    require(s['landmarks_hours']==HOURS and m['02']['horizon_hours']==48 and all(m[k]['landmarks_hours']==HOURS for k in m if k!='02'), 'Landmark/horizon mismatch')
    require(s['stage04_legacy_registry_match'] and s['sofa_reference_included'] and m['03b']['sofa_reference'] is not None, 'Stage 03 registry or SOFA reference missing')
    require(sha(a.extract_script)==m['02']['script_sha256']==m['02a']['script_sha256']==m['02a']['stage02_script_sha256'], 'Integrated Stage 02 script SHA mismatch')
    require(sha(a.harmonize_script)==s['script_sha256'] and all(m[k]['script_sha256']==s['script_sha256'] for k in ('03a','03b','03c','03d')), 'Integrated Stage 03 script SHA mismatch')
    require(h['02']==s['stage02_manifest_sha256']==m['02a']['stage02_manifest_sha256'] and h['02a']==s['stage02a_manifest_sha256'], 'Stage 02 lineage mismatch')
    for k in ('03a','03b','03c','03d'):
        require(s['manifests'][k]['sha256']==h[k] and (a.input/s['manifests'][k]['path']).resolve()==paths[k].resolve(), f'Stage 03 summary mismatch: {k}')
    for k in ('02','02a','03a','03b','03c'):
        require(m['03d']['upstream_manifest_sha256'][k]==h[k], f'03d lineage mismatch: {k}')
    require(sha(a.cohorts/'01_cohort_manifest.json')==m['02']['stage01_manifest_sha256'], 'Stage 01 manifest mismatch')
    subtype_path=a.input/'03d_stroke_type_landmark_eligibility.csv'
    upstream_subtype=a.audit/'02a_stroke_type_landmark_eligibility.csv'
    require(sha(subtype_path)==s['stroke_type_landmark_audit_sha256']==sha(upstream_subtype)==m['03a']['input_sha256'][upstream_subtype.name], 'Stroke subtype audit lineage mismatch')
    return h,sha(summary_path)


STROKE_TYPES=('ischemic','hemorrhagic','mixed')
STROKE_POLICY='Fixed Stage 01 cohort metadata; final landmark_scores only; not a predictor.'


def verify_stroke_metadata(a, ref, cohorts):
    """Verify the Stage 03 baseline metadata against the reconstructed cohort."""
    for db,c in cohorts.items():
        expected=c[[ID,PID,'stroke_type']].astype('string').set_index(ID).sort_index()
        if (not expected.index.is_unique or not expected[PID].is_unique or
                expected.isna().any().any() or not expected.stroke_type.isin(STROKE_TYPES).all()):
            raise ValueError(f'{db}: invalid reconstructed stroke metadata')
        for name in ('baseline_candidates','demographics_raw'):
            actual=ref.small(ref.locate(a.input/db,name),a.chunksize,[ID,PID,'stroke_type']).astype('string').set_index(ID).sort_index()
            if not actual.equals(expected):
                raise ValueError(f'{db}/{name}: stroke metadata mismatch')


def attach_stroke_type(scores,c):
    """Attach metadata after all scientific score calculations are complete."""
    if 'stroke_type' in scores or not c.index.is_unique or not c.stroke_type.isin(STROKE_TYPES).all():
        raise ValueError('Invalid source stroke metadata or existing score column')
    if not scores[ID].map(c[PID]).eq(scores[PID]).fillna(False).all():
        raise ValueError('Stroke metadata patient/stay mismatch')
    scores=scores.copy()
    scores['stroke_type']=scores[ID].map(c.stroke_type).astype('string')
    if not scores.stroke_type.isin(STROKE_TYPES).all():
        raise ValueError('Missing or invalid stroke_type in final scores')
    return scores


def stroke_landmark_report(a,ref,final,work):
    """Independently verify persisted score metadata and aggregate outcomes.

    Outcomes are read only for aggregate auditing, never joined to exported scores.
    No patient identifiers or outcomes are exported in the public report.
    """
    rows=[]; score_hashes={}
    for db in DBS:
        fields=[ID,PID,'stroke_type']
        base=ref.small(ref.locate(a.input/db,'baseline_candidates'),a.chunksize,fields).set_index(ID)
        outcome=ref.small(ref.locate(a.input/db,'outcomes'),a.chunksize,[ID,PID,'mortality']).set_index(ID)
        if (not base.index.is_unique or not outcome.index.is_unique or
                not base[PID].is_unique or set(base.index)!=set(outcome.index) or
                not base[PID].eq(outcome[PID].reindex(base.index)).fillna(False).all() or
                not base.stroke_type.isin(STROKE_TYPES).all()):
            raise ValueError(f'{db}: invalid baseline/outcome metadata')
        mortality=pd.to_numeric(outcome.mortality,errors='raise')
        if not mortality.isin([0,1]).all(): raise ValueError(f'{db}: invalid mortality')
        path=ref.locate(final/db,'landmark_scores')
        scores=ref.small(path,a.chunksize,fields+['landmark_hours'])
        scores['landmark_hours']=pd.to_numeric(scores.landmark_hours,errors='raise')
        if (scores.duplicated([ID,'landmark_hours']).any() or
                not scores.landmark_hours.isin(HOURS).all() or
                not scores[ID].map(base[PID]).eq(scores[PID]).fillna(False).all() or
                not scores[ID].map(base.stroke_type).eq(scores.stroke_type).fillna(False).all()):
            raise ValueError(f'{db}: final score stroke metadata mismatch')
        for h in HOURS:
            z=scores.loc[scores.landmark_hours.eq(h)]
            for kind in STROKE_TYPES:
                x=z.loc[z.stroke_type.eq(kind)]
                n=len(x); deaths=int(x[ID].map(mortality).sum())
                rows.append(dict(database=db,landmark_hours=h,stroke_type=kind,
                                 eligible_patients=n,deaths=deaths,survivors=n-deaths,
                                 mortality_pct=100*deaths/n if n else np.nan,
                                 eligible_cohort_pct=100*n/len(z) if len(z) else np.nan))
        score_hashes[db]=sha(path)
    actual=pd.DataFrame(rows)
    expected=pd.read_csv(a.input/'03d_stroke_type_landmark_eligibility.csv')
    expected=expected.loc[expected.landmark_hours.isin(HOURS)]
    keys=['database','landmark_hours','stroke_type']
    counts=['eligible_patients','deaths','survivors']
    pct=['mortality_pct','eligible_cohort_pct']
    if expected.duplicated(keys).any(): raise ValueError('Duplicate upstream subtype keys')
    x=actual.set_index(keys).sort_index(); y=expected.set_index(keys).sort_index()
    if (not x.index.equals(y.index) or not x[counts].eq(y[counts]).all().all() or
            not np.allclose(x[pct],y[pct],rtol=0,atol=1e-10,equal_nan=True)):
        raise ValueError('Final score subtype counts differ from Stage 03')
    actual.to_csv(work/'04_stroke_type_landmark_eligibility.csv',index=False)
    return score_hashes


def bmi_landmark_report(ref, work, final, chunksize):
    """Independent coverage audit: join a single baseline to eligible score keys."""
    rows=[]; summary={}; source_rows=[]
    manifest=json.loads((final/'04d_manifest.json').read_text())
    for db in DBS:
        p=ref.locate(final/db,'bmi_admission')
        if sha(p)!=manifest['bmi_admission_sha256'][db]: raise ValueError('Final BMI hash mismatch')
        b=QUALITY.read(ref,p)
        z=QUALITY.read(ref,ref.locate(final/db,'landmark_scores'),[ID,PID,'landmark_hours'])
        if not b[ID].is_unique or z.duplicated([ID,'landmark_hours']).any() or not z[ID].isin(b[ID]).all(): raise ValueError('BMI join keys invalid')
        if not z[ID].map(b.set_index(ID)[PID]).eq(z[PID]).all(): raise ValueError('BMI patient mismatch')
        v=z.merge(b[[ID,'BMI_admission','BMI_causal_reference','height_source']],on=ID,how='left',validate='many_to_one')
        if v.groupby(ID)['BMI_admission'].nunique(dropna=False).gt(1).any(): raise ValueError('BMI changed over landmarks')
        for h in HOURS:
            x=v.loc[v.landmark_hours.eq(h),'BMI_admission']; n=len(x); available=int(x.notna().sum())
            rows.append(dict(database=db,landmark_hours=h,eligible_patients=n,patients_available=available,patients_missing=n-available,missing_pct=100*(n-available)/n if n else None,causal_reference_available=int(v.loc[v.landmark_hours.eq(h),'BMI_causal_reference'].notna().sum()),retrospective_bmi_count=int((x.notna()&v.loc[v.landmark_hours.eq(h),'height_source'].eq('early_chart_late_store')).sum())))
        for scope,bb in [('full_cohort',b),('eligible_at_3h',b[b[ID].isin(z.loc[z.landmark_hours.eq(3),ID])])]:
            x=bb.BMI_admission; src=bb.height_source
            source_rows.append(dict(database=db,population=scope,policy=BMI_POLICY if db=='mimic' else 'eICU_reference',patients=len(bb),height_available=int(bb.height.notna().sum()),weight_available=int(bb.weight.notna().sum()),bmi_available=int(x.notna().sum()),bmi_missing=int(x.isna().sum()),bmi_missing_pct=100*x.isna().mean(),height_from_early_chart=int(src.eq('chart_by_3h').sum()),height_from_omr=int(src.eq('prior_omr').sum()),height_from_late_store=int(src.eq('early_chart_late_store').sum()),retrospective_bmi_count=int((x.notna()&src.eq('early_chart_late_store')).sum()),causal_reference_available=int(bb.BMI_causal_reference.notna().sum()),bmi_quarantined=int(bb.bmi_review.eq('quarantined').sum()),bmi_median=x.median(),bmi_q1=x.quantile(.25),bmi_q3=x.quantile(.75)))
        summary[db]={'cohort_stays':len(b),'available':int(b.BMI_admission.notna().sum()),'missing':int(b.BMI_admission.isna().sum()),'causal_reference_available':int(b.BMI_causal_reference.notna().sum()),'retrospective_bmi_count':int((b.BMI_admission.notna()&b.height_source.eq('early_chart_late_store')).sum())}
    pd.DataFrame(rows).to_csv(work/'04_bmi_admission_landmark_coverage.csv',index=False)
    pd.DataFrame(source_rows).to_csv(work/'04_bmi_source_coverage.csv',index=False)
    return summary


# Verification is optional, but an explicitly supplied reference must be valid.
# Read and validate it before creating any work directory or deriving features.
BMI_REFERENCE_COUNTS = (
    'patients','height_available','weight_available','bmi_available','bmi_missing',
    'height_from_early_chart','height_from_omr','height_from_late_store',
    'retrospective_bmi_count','bmi_quarantined')
BMI_REFERENCE_QUANTILES = ('bmi_median','bmi_q1','bmi_q3')
BMI_REFERENCE_META = ('chartevents','omr','baseline_scan_counts','height_scan_counts',
                      'omr_scan_counts','late_height_conflicts','omr_conflicts')


def preflight_bmi_reference(a, ref=None):
    """Validate the requested reference without reading patient-level data.

    Return a snapshot of reference hashes, metadata and aggregate CSV.  The
    snapshot is checked again before publication; an explicitly requested audit
    is never silently skipped.  No reference is required when the flag is absent.
    """
    if a.verify_bmi_audit is None:
        return None
    folder=Path(a.verify_bmi_audit).resolve()
    path=folder/'bmi_retrospective_coverage.csv'
    manifest=folder/'bmi_retrospective_manifest.json'
    def require(ok,msg):
        if not bool(ok): raise ValueError(msg)
    for f in (manifest,path):
        if not f.is_file():
            raise FileNotFoundError(f'Optional BMI audit reference missing: {f}. '
                'Restore the original files, correct --verify-bmi-audit, or omit '
                '--verify-bmi-audit to run without this optional comparison.')
    manifest_bytes=manifest.read_bytes(); coverage_bytes=path.read_bytes()
    mh=hashlib.sha256(manifest_bytes).hexdigest()
    ch=hashlib.sha256(coverage_bytes).hexdigest()
    m=json.loads(manifest_bytes)
    require(isinstance(m,dict) and m.get('complete') is True and
            m.get('reference_reproduction') is True and m.get('coverage_sha256')==ch and
            m.get('bmi_bounds')==[a.bmi_min,a.bmi_max], 'BMI audit reference invalid (completion, hash or bounds)')
    for k in BMI_REFERENCE_META:
        require(k in m, f'BMI audit manifest missing field: {k}')
    for k in ('chartevents','omr','baseline_scan_counts','height_scan_counts','omr_scan_counts'):
        require(isinstance(m[k],dict) and bool(m[k]), f'BMI audit invalid metadata: {k}')
    for k in ('late_height_conflicts','omr_conflicts'):
        require(type(m[k]) is int and m[k]>=0, f'BMI audit invalid count: {k}')
    # Detect a different source file before the expensive raw scans.
    if ref is not None:
        for k,root in (('chartevents',a.mimic_root/'icu'),('omr',a.mimic_root/'hosp')):
            require(BASELINE_BMI.signature(ref.locate(root,k))==m[k],
                    'BMI raw source differs from reference before computation: '+k)
    expected=pd.read_csv(io.BytesIO(coverage_bytes))
    keys=['database','population','policy']
    require(set(keys+list(BMI_REFERENCE_COUNTS)+list(BMI_REFERENCE_QUANTILES))<=set(expected.columns),
            'BMI audit CSV missing required columns')
    require(not expected[keys].isna().any().any() and not expected.duplicated(keys).any(),
            'BMI audit CSV contains missing or duplicate keys')
    for db in DBS:
        for scope in ('full_cohort','eligible_at_3h'):
            policies=(BMI_POLICY,'F_causal_reference') if db=='mimic' else ('eICU_reference',)
            for policy in policies:
                rows=expected.loc[expected.database.eq(db)&expected.population.eq(scope)&expected.policy.eq(policy)]
                require(len(rows)==1, f'BMI audit reference missing key: {db}/{scope}/{policy}')
                r=rows.iloc[0]
                counts=pd.to_numeric(r[list(BMI_REFERENCE_COUNTS)],errors='raise').to_numpy(dtype=float)
                require(np.isfinite(counts).all() and (counts>=0).all() and (counts==np.floor(counts)).all(),
                        f'BMI audit invalid counts: {db}/{scope}/{policy}')
                n,h,w,b,missing,early,omr,late,retro,quarantined=counts
                require(max(h,w,missing,quarantined)<=n and b<=min(h,w) and b+missing==n and
                        retro<=min(b,late) and early+omr+late<=h,
                        f'BMI audit inconsistent counts: {db}/{scope}/{policy}')
                q=pd.to_numeric(r[list(BMI_REFERENCE_QUANTILES)],errors='raise').to_numpy(dtype=float)
                median,q1,q3=q
                require((b==0 and np.isnan(q).all()) or
                        (b>0 and np.isfinite(q).all() and a.bmi_min<=q1<=median<=q3<=a.bmi_max),
                        f'BMI audit invalid quantiles: {db}/{scope}/{policy}')
    return {'manifest_sha256':mh,'coverage_sha256':ch,'manifest':m,'expected':expected}


def verify_bmi_reference(work,a,preflight=None):
    if a.verify_bmi_audit is None: return None
    current=preflight_bmi_reference(a)
    if preflight is not None:
        for k in ('manifest_sha256','coverage_sha256'):
            if current[k]!=preflight[k]: raise ValueError('BMI audit reference changed since preflight: '+k)
    m=current['manifest']; expected=current['expected']
    actual=pd.read_csv(work/'04_bmi_source_coverage.csv')
    for db in DBS:
        if db=='mimic':
            meta=json.loads((work/'04a_biomarkers'/db/'bmi_source_metadata.json').read_text())
            for k in BMI_REFERENCE_META:
                if meta[k]!=m[k]: raise ValueError('BMI raw source or scan differs from reference: '+k)
        for scope in ('full_cohort','eligible_at_3h'):
            z=actual.loc[actual.database.eq(db)&actual.population.eq(scope)]
            r=expected.loc[expected.database.eq(db)&expected.population.eq(scope)&expected.policy.eq(BMI_POLICY if db=='mimic' else 'eICU_reference')]
            if len(z)!=1 or len(r)!=1: raise ValueError('BMI reference keys mismatch')
            for k in ('patients','height_available','weight_available','bmi_available','bmi_missing','height_from_early_chart','height_from_omr','height_from_late_store','retrospective_bmi_count','bmi_quarantined','bmi_median','bmi_q1','bmi_q3'):
                if not np.isclose(z[k].item(),r[k].item(),rtol=1e-10,atol=1e-10,equal_nan=True): raise ValueError(f'BMI reference mismatch {db}/{scope}/{k}')
            if db=='mimic':
                f=expected.loc[expected.database.eq(db)&expected.population.eq(scope)&expected.policy.eq('F_causal_reference')]
                if len(f)!=1 or z.causal_reference_available.item()!=f.bmi_available.item(): raise ValueError('BMI causal reference coverage mismatch')
    return {'verified':True,'manifest_sha256':current['manifest_sha256'],'coverage_sha256':current['coverage_sha256']}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','cohorts','output'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--events',type=Path,required=True,help='Integrated Stage 02 output')
    p.add_argument('--audit',type=Path,help='Default: EVENTS/02a_audit')
    p.add_argument('--harmonized',type=Path,help='Default: INPUT/03b_harmonized_events')
    p.add_argument('--extract-script',type=Path,default=Path(__file__).with_name('02_extract_p6_events.py'))
    p.add_argument('--harmonize-script',type=Path,default=Path(__file__).with_name('03_harmonize_p6_events.py'))
    p.add_argument('--mimic-root',type=Path,default=Path('/home/ddimopoulos/Datasets/00_Datasets/mimic-iv-3_1'))
    p.add_argument('--eicu-root',type=Path,default=Path('/home/ddimopoulos/Datasets/00_Datasets/eicu-2_0'))
    p.add_argument('--chunksize',type=int,default=250000)
    p.add_argument('--rar-hours',type=int,choices=[3],default=3,help='Primary rule fixed at 3h; sensitivity at 1h and 6h')
    p.add_argument('--fio2-minutes',type=int,default=120)
    p.add_argument('--support-minutes',type=int,default=120)
    p.add_argument('--bmi-min',type=float,default=5)
    p.add_argument('--bmi-max',type=float,default=150)
    p.add_argument('--drug-weight-min',type=float,default=20)
    p.add_argument('--drug-weight-max',type=float,default=350)
    p.add_argument('--format',choices=['parquet','csv'],default='parquet')
    p.add_argument('--verify-bmi-audit',type=Path,help='Optional prior retrospective audit folder; validate before computation and compare aggregate reproduction before publication')
    p.add_argument('--use-provisional',action='store_true')
    a=p.parse_args(argv)
    if not (a.use_provisional and a.chunksize>0 and a.fio2_minutes>=0 and a.support_minutes>=0 and 0<a.bmi_min<a.bmi_max and 0<a.drug_weight_min<a.drug_weight_max and all(math.isfinite(x) for x in (a.bmi_min,a.bmi_max,a.drug_weight_min,a.drug_weight_max))): p.error('Invalid options or missing --use-provisional')
    if int(pd.__version__.split('.')[0])<2: p.error('pandas >= 2 required')
    if a.format=='parquet':
        try: import pyarrow.parquet
        except ImportError: p.error('Parquet requires pyarrow')
    try:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD;rank=comm.Get_rank();size=comm.Get_size()
    except ImportError:
        if any(k in os.environ for k in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','PMIX_RANK')): raise RuntimeError('mpi4py required under MPI')
        comm=None;rank=0;size=1
    for k in ('input','events','cohorts','output','extract_script','harmonize_script','mimic_root','eicu_root'):
        setattr(a,k,getattr(a,k).resolve())
    a.verify_bmi_audit=a.verify_bmi_audit.resolve() if a.verify_bmi_audit is not None else None
    a.audit=a.audit.resolve() if a.audit else a.events/'02a_audit'
    a.harmonized=a.harmonized.resolve() if a.harmonized else a.input/'03b_harmonized_events'
    a.audit_script=a.extract_script
    a.finalize_script=a.harmonize_script
    a.biomarker_script=Path(__file__).resolve()
    a.scripts={'02':a.extract_script,'02a':a.extract_script,'03b':a.harmonize_script,'03d':a.harmonize_script,'04a':a.biomarker_script,'04b':a.biomarker_script,'04c':a.biomarker_script}
    # Load original helper modules; never execute their CLI or bypass SHA checks.
    harm=load_stage03(a.harmonize_script);ref,audit=harm.load_stage02(a.extract_script)
    setup=None
    bmi_preflight=None
    if rank==0:
        work=None
        try:
            if a.output.exists(): raise FileExistsError(a.output)
            if any(a.output.is_relative_to(x) for x in (a.input,a.events,a.cohorts,a.audit,a.harmonized,a.mimic_root,a.eicu_root)): raise ValueError('Output must not be within upstream data')
            upstream,stage03_hash=validate_upstream(a,ref)
            bmi_preflight=preflight_bmi_reference(a,ref)
            if bmi_preflight is None:
                print('BMI reference: no optional audit comparison requested',flush=True)
            else:
                print('BMI reference: preflight passed; final aggregate comparison remains required',flush=True)
            a.output.parent.mkdir(parents=True,exist_ok=True)
            work=Path(tempfile.mkdtemp(prefix='.04_pipeline_',dir=a.output.parent))
            setup=(work,upstream,stage03_hash,None)
        except Exception:
            setup=(work,None,None,traceback.format_exc())
    if comm: setup=comm.bcast(setup,root=0)
    work,upstream,stage03_hash,error=setup
    if error: raise RuntimeError(error)
    a.biomarkers=work/'04a_biomarkers';a.scores=work/'04b_scores';a.derived_audit=work/'04c_audit'
    def args_for(out, keys=None):
        d=vars(a).copy();d['output']=out
        if keys is not None: d['scripts']={k:a.scripts[k] for k in keys}
        return SimpleNamespace(**d)
    final=work/'04d_final';error=None
    try:
        if rank==0: print('04a: deriving biomarkers and fixed baseline BMI (policy G)',flush=True)
        BIOMARKERS.run(args_for(a.biomarkers),ref,harm,comm,rank,size)
        if rank==0: print('04b v2: computing GCS and SOFA proxies',flush=True)
        SCORES.run(args_for(a.scores),ref,audit,harm,comm,rank,size)
        if rank==0: print('04c: auditing derived features',flush=True)
        QUALITY.run(args_for(a.derived_audit,('02','02a','03b','03d','04a','04b')),ref,audit,harm,BIOMARKERS,SCORES,comm,rank,size)
        if rank==0: print('04d: final screening and revised SOFA candidates',flush=True)
        FINALIZE.run(args_for(final),ref,audit,harm,BIOMARKERS,SCORES,QUALITY,comm,rank,size)
    except Exception:
        error=traceback.format_exc()
    errors=comm.gather(error,root=0) if comm else [error];error=None
    if rank==0:
        try:
            failures=[e for e in errors if e]
            if failures: raise RuntimeError('\n'.join(failures))
            bmi=bmi_landmark_report(ref,work,final,a.chunksize)
            bmi_reference=verify_bmi_reference(work,a,bmi_preflight)
            stroke_score_hashes=stroke_landmark_report(a,ref,final,work)
            for path in final.iterdir():
                if (work/path.name).exists(): raise FileExistsError(work/path.name)
                path.rename(work/path.name)
            final.rmdir()
            paths={'04a':a.biomarkers/'04a_manifest.json','04b':a.scores/'04b_manifest.json','04c':a.derived_audit/'04c_manifest.json','04d':work/'04d_manifest.json'}
            m={k:json.loads(p.read_text()) for k,p in paths.items()}
            if not all(x['complete'] for x in m.values()): raise ValueError('Incomplete sub-stage')
            summary=dict(complete=True,stage='04',script_sha256=sha(Path(__file__)),upstream_manifest_sha256=upstream,stage03_run_summary_sha256=stage03_hash,manifests={k:{'path':str(p.relative_to(work)),'sha256':sha(p)} for k,p in paths.items()},mpi_ranks=size,landmarks_hours=HOURS,expanded_common=93,time_varying_biomarkers=list(DERIVED),bmi_policy=BMI_POLICY,bmi_policy_description=BMI_POLICY_DESCRIPTION,bmi_admission=bmi,bmi_reference_verification=bmi_reference,bmi_source_coverage_sha256=sha(work/'04_bmi_source_coverage.csv'),bmi_landmark_coverage_sha256=sha(work/'04_bmi_admission_landmark_coverage.csv'),gcs_version='04b_v2',sofa_role='provisional missing-zero proxy; reference audit only',expected_rows=m['04d']['expected_rows'],provisional=True)
            summary.update(stroke_type_policy=STROKE_POLICY,
                           stroke_type_landmark_audit_sha256=sha(work/'04_stroke_type_landmark_eligibility.csv'),
                           landmark_scores_sha256=stroke_score_hashes)
            (work/'04_run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            if a.output.exists(): raise FileExistsError(a.output)
            work.rename(a.output)
            print('Completed:',a.output,flush=True)
        except Exception:
            error=traceback.format_exc()
            if work.exists():
                (work/'04_error.txt').write_text(error,encoding='utf-8')
                error+=f'\nDiagnostic files: {work}'
    if comm: error=comm.bcast(error,root=0)
    if error: raise RuntimeError(error)


if __name__=='__main__':
    main()
