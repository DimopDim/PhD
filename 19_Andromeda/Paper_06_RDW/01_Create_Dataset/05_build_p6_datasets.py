#!/usr/bin/env python3
"""P6 integrated Stage 05: aggregation, independent validation, publication.
Preserves the original 05/06/07 scientific routines and 428-column contract (422 predictors, four metadata fields, two outcomes).
Requires integrated Stages 02, 03 and the exact Stage 04 script that produced
its inputs. BMI policy G is retrospective; not guaranteed available at prediction.
Only aggregation uses MPI; rank 0 validates and publishes. No fitting or encoding.
Private patient-level data must remain on the secure server.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, shutil, tempfile, traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

HOURS=list(range(3,49,3))
DBS=('mimic','eicu')
ID='p6_stay_id'; PID='p6_patient_id'; H='landmark_hours'
BMI_POLICY='G_late_store_early_observation'
STROKE='stroke_type'
STROKE_TYPES=('ischemic','hemorrhagic','mixed')
STROKE_POLICY='Fixed Stage 01 cohort metadata; not a predictor.'

def require(ok,message):
    if not bool(ok): raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def load(path,name):
    s=importlib.util.spec_from_file_location(name,path)
    if s is None or s.loader is None: raise ImportError(path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def subtype_report(x,db):
    """Aggregate persisted rows; no identifiers or individual outcomes exported."""
    require(x[STROKE].isin(STROKE_TYPES).all(),f'{db}: invalid stroke_type')
    require(not x.duplicated([ID,H]).any() and x[H].isin(HOURS).all(),f'{db}: subtype landmark keys')
    require(x.groupby(ID)[STROKE].nunique(dropna=False).eq(1).all(),f'{db}: stroke_type changed within stay')
    require(x.Mortality.isin([0,1]).all(),f'{db}: invalid mortality')
    rows=[]
    for h in HOURS:
        g=x[x[H].eq(h)]
        for kind in STROKE_TYPES:
            y=g[g[STROKE].eq(kind)]; n=len(y); d=int(y.Mortality.sum())
            rows.append(dict(database=db,landmark_hours=h,stroke_type=kind,eligible_patients=n,deaths=d,survivors=n-d,mortality_pct=100*d/n if n else np.nan,eligible_cohort_pct=100*n/len(g) if len(g) else np.nan))
    return pd.DataFrame(rows)


def compare_subtypes(actual,expected,db=None):
    """Exact counts and complete keys, including empty subtype categories."""
    keys=['database',H,STROKE]; counts=['eligible_patients','deaths','survivors']; pct=['mortality_pct','eligible_cohort_pct']
    if db is not None: expected=expected[expected.database.eq(db)]
    for frame in (actual,expected):
        require(set(keys+counts+pct)<=set(frame.columns) and not frame.duplicated(keys).any(),'Invalid subtype audit schema')
    x=actual.set_index(keys).sort_index(); y=expected.set_index(keys).sort_index()
    require(x.index.equals(y.index) and x[counts].eq(y[counts]).all().all() and np.allclose(x[pct],y[pct],rtol=0,atol=1e-10,equal_nan=True),'Stroke subtype counts differ from upstream')


def check_stroke_keys(x,c,db):
    """Patient/stay identity and fixed subtype must match the reconstructed Stage 01 cohort."""
    require(c.index.is_unique and c[PID].is_unique and c[STROKE].isin(STROKE_TYPES).all(),f'{db}: invalid cohort stroke metadata')
    require(x[STROKE].isin(STROKE_TYPES).all() and x[ID].map(c[PID]).eq(x[PID]).fillna(False).all() and x[ID].map(c[STROKE]).eq(x[STROKE]).fillna(False).all(),f'{db}: patient/stay/stroke metadata mismatch')


def validate_fixed_bmi(x,c,db,ref,score,a,m,m4,cov):
    """Independently compare every persisted row with the hashed baseline file.
    Includes missingness, aliases, formula, causal reference, and source counts.
    No retrospective provenance or alternative BMI is added as a predictor.
    """
    path=ref.locate(a.finalized/db,'bmi_admission')
    require(sha(path)==m4['bmi_admission_sha256'][db]==m['database_file_sha256'][db]['bmi_admission'],f'{db}: BMI hash mismatch')
    cols=[ID,PID,'BMI_admission','BMI_baseline','Height_baseline_cm','Weight_baseline_kg','BMI_causal_reference','height_source']
    b=score.read(ref,path,a.chunksize,cols)
    for k in (ID,PID): b[k]=b[k].astype('string')
    cc=c.set_index(ID)
    require(b[ID].is_unique and set(b[ID])==set(cc.index) and b[ID].map(cc[PID]).eq(b[PID]).fillna(False).all(),f'{db}: BMI baseline keys')
    b=b.set_index(ID)
    for k in cols[2:-1]: b[k]=pd.to_numeric(b[k],errors='raise').astype(float)
    z=b.BMI_admission; h=b.Height_baseline_cm; w=b.Weight_baseline_kg
    require(h.dropna().between(100,250).all() and w.dropna().between(2,500).all(),f'{db}: BMI component bounds')
    raw=w/(h/100.)**2; expected=raw.where(raw.between(m4['bmi_min'],m4['bmi_max']))
    require(np.array_equal(z.to_numpy(),b.BMI_baseline.to_numpy(),equal_nan=True),f'{db}: BMI aliases differ')
    require(np.allclose(z,expected,rtol=1e-10,atol=1e-10,equal_nan=True),f'{db}: BMI formula or screening differs')
    src=b.height_source.astype('string'); late=src.eq('early_chart_late_store')
    require(src.isin(['missing','chart_by_3h','prior_omr','early_chart_late_store'] if db=='mimic' else ['missing','eicu_admission']).all(),f'{db}: BMI source')
    require(h.isna().eq(src.eq('missing')).all(),f'{db}: BMI height/source mismatch')
    require(np.array_equal(z.where(~late).to_numpy(),b.BMI_causal_reference.to_numpy(),equal_nan=True),f'{db}: causal reference differs')
    actual=x.BMI_admission.to_numpy(dtype=float); expected=x[ID].map(z).to_numpy(dtype=float)
    require(np.array_equal(actual,expected,equal_nan=True),f'{db}: wide BMI values/missingness differ from Stage 04')
    require(x.groupby(ID).BMI_admission.nunique(dropna=False).le(1).all(),f'{db}: BMI changed within stay')
    rows=[]
    for hour in HOURS:
        g=x[x[H].eq(hour)]; bb=b.loc[g[ID]]; n=len(g); count=int(g.BMI_admission.notna().sum())
        d=dict(database=db,landmark_hours=hour,eligible_patients=n,patients_available=count,patients_missing=n-count,causal_reference_available=int(bb.BMI_causal_reference.notna().sum()),retrospective_bmi_count=int((bb.BMI_admission.notna()&bb.height_source.eq('early_chart_late_store')).sum()))
        for k in list(d)[2:]: require(d[k]==cov.at[(db,hour),k],f'{db} {hour}h: BMI coverage mismatch {k}')
        rows.append(dict(**d,missing_pct=100*(n-count)/n if n else np.nan,patient_level_exact_match=True))
    return rows

def _aggregation_namespace():
    import argparse, hashlib, importlib.util, json, os, shutil, tempfile, traceback
    from pathlib import Path
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd

    ID='p6_stay_id'; PID='p6_patient_id'; H='landmark_hours'
    F='feature_name'; V='value'; UNIT='target_unit'; OBS='p6_event_offset_minutes'; AV='p6_available_offset_minutes'; END='valid_until_minutes'
    SRC='source_table'; HOURS=list(range(3,49,3)); DBS=('mimic','eicu'); AGGS=['min','median','mean','max']
    KEY=[PID,ID,H]; META=KEY+[STROKE]; TARGETS=['LOS','Mortality']; BASE=['Age','Gender','Ethnicity','Height']; GCS=['GCS_'+s for s in AGGS]; BIO=['ANC','ALC','NLR','PLR','RAR','PP_NIBP','PP_ART','ePWV_NIBP','ePWV_ART']
    # Only the three integrated upstream scripts are required.
    LEDGER_COLS=[ID,PID,F,V,UNIT,SRC,OBS,AV,END,'quality_flag','dedup_status']


    def require(ok,msg):
        if not ok: raise ValueError(msg)


    def sha(path):
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()


    def mod(path,name):
        s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


    def num(s):return pd.to_numeric(s,errors='raise').astype(float)


    def read(ref,score,path,size,cols):
        # Use upstream reader: no Parquet numeric -> string -> numeric round-trip.
        x=score.read(ref,path,size,cols)
        for k in [ID,PID]:
            if k in x:x[k]=x[k].astype('string')
        return x


    def registry(raw,bio):
        require(not raw[F].duplicated().any() and not bio[F].duplicated().any(),'Duplicate feature registry key')
        require(raw.original_common.sum()==74 and raw.common_point_mapping.sum()==93 and raw.loc[raw.original_common,'common_point_mapping'].all(),'93/74 registry mismatch')
        r=raw[raw.common_point_mapping].set_index(F);b=bio.set_index(F)
        require(set(b.index)==set(BIO),'Biomarker registry mismatch')
        features=sorted(r.index);require(not set(features)&set(BIO+BASE+['Weight','GCS','SOFA']),'Overlapping concepts')
        rows=[]
        def add(col,concept,unit,agg,source,role,dtype):rows.append(dict(column=col,concept=concept,unit=unit,aggregation=agg,source=source,role=role,dtype=dtype))
        for k in KEY:add(k,k,'hours' if k==H else '', 'none','cohort','metadata','int16' if k==H else 'string')
        add(STROKE,STROKE,'','constant_per_stay','01_cohort','metadata','string')
        for f in features:
            for s in AGGS:add(f+'_'+s,f,r.at[f,UNIT],s,'03d_versioned;04b_v2_text_for_GCS_components' if f in ['GCS_E','GCS_M','GCS_V'] else '03d_versioned','predictor','float64')
        for f in BIO:
            for s in AGGS:add(f+'_'+s,f,b.at[f,UNIT],s,'04d_corrected_biomarkers','predictor','float64')
        for s in AGGS:add('GCS_'+s,'GCS','score',s,'04b_v2_GCS_preserved_in_04d','predictor','float64')
        add('SOFA','SOFA','score','rolling_up_to_24h','04d_missing_zero_proxy','predictor_candidate_sofa','float64')
        for f,u,dt in [('Age','years','float64'),('Gender','','string'),('Ethnicity','','string'),('Height','cm','float64')]:add(f,f,u,'first_available' if f=='Height' else 'baseline','03d_baseline_and_ledger','predictor',dt)
        add('BMI_admission','BMI','kg/m2','baseline','04d_bmi_admission_policy_G','predictor','float64')
        for s in AGGS:add('Weight_'+s,'Weight','kg',s,'03d_baseline_and_ledger','predictor','float64')
        for f,u,dt in [('LOS','days','float64'),('Mortality','binary','int8')]:add(f,f,u,'constant_per_stay','02_outcomes','outcome',dt)
        d=pd.DataFrame(rows);require(len(d)==428 and not d.column.duplicated().any(),'Unexpected column count');return features,d


    def validate_ids(z,c):
        require(z[ID].notna().all() and z[PID].notna().all() and z[ID].map(c[PID]).eq(z[PID]).fillna(False).all(),'Patient/stay mismatch')


    def validate_clocks(z,c,allow_height=False):
        validate_ids(z,c)
        for k in [OBS,AV,V]:z[k]=num(z[k])
        valid=np.isfinite(z[OBS])&np.isfinite(z[AV])&np.isfinite(z[V])&z[AV].ge(z[OBS])&z[AV].le(z[ID].map(c._cutoff))
        valid &= z[OBS].ge(0)|(z[F].eq('Height') if allow_height else False)
        require(valid.fillna(False).all(),'Invalid observation, availability or value')
        if END in z:
            z[END]=num(z[END]);require((z[END].isna()|np.isfinite(z[END])).all(),'Invalid version end')
        return z


    def active(g,t):return g[OBS].le(t)&g[AV].le(t)&(g[END].isna()|g[END].gt(t))


    def aggregate(g,ids,features):
        cols=[f+'_'+s for f in features for s in AGGS]
        if g.empty:return pd.DataFrame(np.nan,index=ids,columns=cols,dtype='float64')
        a=g.groupby([ID,F],sort=False,observed=True)[V].agg(AGGS).unstack(F)
        a.columns=[f+'_'+s for s,f in a.columns]
        return a.reindex(index=ids,columns=cols).astype('float64')


    def anthropometry(g,b,ids):
        # For the separate height and serial weight predictors use earliest available height, with
        # pre-ICU known heights preferred; admission weight is a time-zero event.
        raw=g[g[F].eq('Height')][[ID,OBS,AV,V]].copy();raw['_initial']=raw[AV].clip(lower=0)
        h=raw.groupby([ID,OBS,'_initial'],sort=False).agg(lo=(V,'min'),hi=(V,'max'),Height=(V,'median')).reset_index()
        h=h[h.hi.sub(h.lo).le(2)].sort_values([ID,'_initial',OBS],ascending=[True,True,False]).drop_duplicates(ID).set_index(ID).Height
        height=b.Height_admission_cm.combine_first(h).reindex(ids)
        w=g[g[F].eq('Weight')][[ID,OBS,V]].copy();wb=b[['Weight_admission_kg']].dropna().rename(columns={'Weight_admission_kg':V}).reset_index();wb[OBS]=0.
        wb=wb[~wb[ID].isin(w.loc[w[OBS].eq(0),ID])]
        w=pd.concat([w,wb[[ID,OBS,V]]],ignore_index=True)
        q=w.groupby([ID,OBS],sort=False).agg(lo=(V,'min'),hi=(V,'max'),value=(V,'median')).reset_index();q=q[q.hi.sub(q.lo).le(1)].copy();q[F]='Weight'
        return height,aggregate(q,ids,['Weight'])


    def count_check(g,table,field,features,label):
        require(not table[F].duplicated().any() and set(features)<=set(table[F]),label+': report keys')
        counts=g.groupby(F)[ID].nunique().reindex(features,fill_value=0)
        exp=table.set_index(F)[field].reindex(features)
        require(counts.eq(exp).all(),label+': coverage differs: '+str(list(counts.index[~counts.eq(exp)])))


    def assemble(x,z,s,b,o,ids,features,reg,h):
        # Assemble by explicit key, never by row position. Do not mix snapshots.
        p=aggregate(x[x[F].isin(features)],ids,features);d=aggregate(z,ids,BIO);height,w=anthropometry(x,b,ids)
        gc=s[['GCS_cumulative_'+a for a in AGGS]].rename(columns={'GCS_cumulative_'+a:'GCS_'+a for a in AGGS})
        a=pd.concat([p,d,gc.reindex(ids),s[['SOFA']].reindex(ids),b[['Age','Gender','Ethnicity','BMI_admission']].reindex(ids),height.rename('Height'),w,o[TARGETS].reindex(ids)],axis=1)
        a[PID]=b[PID].reindex(ids);a[H]=h;a[STROKE]=b[STROKE].reindex(ids);a=a.reset_index().reindex(columns=reg.column.tolist())
        for r in reg.itertuples(index=False):a[r.column]=a[r.column].astype(r.dtype)
        require(len(a)==len(ids) and set(a[ID])==set(ids) and not a.duplicated([ID,H]).any() and not a[META+TARGETS].isna().any().any(),'Invalid assembled row keys/outcomes')
        n=a.select_dtypes(include='number');require(not np.isinf(n.to_numpy(dtype=float)).any(),'Infinite output values')
        require(a.LOS.gt(h/24).all() and a.Mortality.isin([0,1]).all(),'Invalid outcome/eligibility')
        return a


    def run_db(a,ref,audit,score,stage,db,c,features,reg,man,tables,maps):
        c=c.set_index(ID);require(c.index.is_unique and c[PID].is_unique,'First-stay cohort not unique');out=stage/db;out.mkdir()
        ledger=ref.locate(a.input/db,'events_versioned');require(sha(ledger)==man['04a']['input_ledger_sha256'][db],'Ledger hash mismatch')
        g=read(ref,score,ledger,a.chunksize,LEDGER_COLS);require(len(g)==int(tables['dbqc'].loc[db,'ledger_rows']),'Ledger rows mismatch');g=validate_clocks(g,c,True)
        r=tables['rawreg'].set_index(F);require(g[F].isin(r.index).all() and g[UNIT].eq(g[F].map(r[UNIT])).all(),'Ledger units or concepts mismatch')
        g=g[g[F].isin(features+['Height','Weight'])].copy()
        b=read(ref,score,ref.locate(a.input/db,'baseline_candidates'),a.chunksize,[ID,PID,STROKE,'Age','Gender','Ethnicity','Height_admission_cm','Weight_admission_kg']);validate_ids(b,c);check_stroke_keys(b,c,db);require(not b[ID].duplicated().any() and set(b[ID])==set(c.index),'Baseline keys');b=b.set_index(ID)
        bmi_path = ref.locate(a.finalized/db, 'bmi_admission')
        require(sha(bmi_path) == man['04d']['bmi_admission_sha256'][db], 'Admission BMI file changed')
        bmi = read(ref,score,bmi_path,a.chunksize,[ID,PID,'BMI_admission'])
        validate_ids(bmi,c)
        require(bmi[ID].is_unique and set(bmi[ID])==set(b.index), 'Admission BMI baseline keys')
        b['BMI_admission'] = num(bmi.set_index(ID)['BMI_admission']).reindex(b.index)
        for f in ['Age','Height_admission_cm','Weight_admission_kg']:b[f]=num(b[f])
        for f in ['Gender','Ethnicity']:b[f]=b[f].astype('string').replace('',pd.NA)
        require(b.Age.between(0,90).all() and b.Height_admission_cm.dropna().between(100,250).all() and b.Weight_admission_kg.dropna().between(2,500).all(),'Baseline validity')
        outcome_path=ref.locate(a.input/db,'outcomes');require(sha(outcome_path)==sha(ref.locate(a.events/db,'outcomes')),'Outcomes file changed')
        o=read(ref,score,outcome_path,a.chunksize,[ID,PID,'LOS','Mortality']);validate_ids(o,c);require(not o[ID].duplicated().any() and set(o[ID])==set(c.index),'Outcome keys');o=o.set_index(ID);o['LOS']=num(o.LOS);o['Mortality']=num(o.Mortality);require(np.isfinite(o.LOS).all() and o.Mortality.isin([0,1]).all(),'Outcome values');require(np.allclose(o.LOS.reindex(c.index),c._end/1440,rtol=0,atol=1e-10),'LOS differs from ICU duration')
        scols=META+['GCS_cumulative_'+s for s in AGGS]+['SOFA','SOFA_components_available','SOFA_observed','SOFA_mode_sensitivity']
        sp=ref.locate(a.finalized/db,'landmark_scores');require(sha(sp)==a.stage04_score_hashes[db],f'{db}: Stage 04 score hash mismatch');s=read(ref,score,sp,a.chunksize,scols);validate_ids(s,c);check_stroke_keys(s,c,db);require(not s.duplicated([ID,H]).any() and s[H].isin(HOURS).all(),'Score keys');require(len(s)==man['04d']['expected_rows'][db],'Score total rows')
        # Read the v2 GCS snapshots to independently verify the copied aggregates.
        # Reuse its exact text decoder to add valid component observations to the
        # common raw GCS_E/M/V features; do not treat untestable text as numeric.
        extra=pd.DataFrame(columns=LEDGER_COLS);text_counts={}
        if db=='eicu':
            xx,text_counts=score.recover_eicu(ref,audit,a,maps);extra=xx[xx[F].isin(['GCS_E','GCS_M','GCS_V'])&xx[V].notna()][LEDGER_COLS].copy();extra=validate_clocks(extra,c)
            require(extra[UNIT].eq('score').all(),'Decoded GCS units')
        reports=[];lqc=[];allrows=[];sofa_qc=[];hashes={'ledger':sha(ledger),'baseline':sha(ref.locate(a.input/db,'baseline_candidates')),'bmi_admission':sha(bmi_path),'outcomes':sha(outcome_path),'scores':sha(sp),'biomarker_snapshots':{},'gcs_snapshots':{}}
        for h in HOURS:
            t=h*60;ids=pd.Index(c.index[c._eligible_end.gt(t)],name=ID);n=len(ids);require(n==int(tables['elig'].loc[(db,h),'eligible_strict_observation_bound']),'Eligibility count mismatch')
            x=g[active(g,t)&g[ID].isin(ids)].copy()
            count_check(x,tables['rawcov'].query('database==@db and landmark_hours==@h'),'patients',features,'03d raw coverage')
            # Preserve numeric ledger measurements. Add decoded text only if no
            # identical source/time/value exists; collapse repeated decoded copies.
            ex=extra[active(extra,t)&extra[ID].isin(ids)].copy();before_extra=len(ex)
            if len(ex):
                k=[ID,F,SRC,OBS,V];ex=ex.sort_values(AV).drop_duplicates(k);existing=x.loc[x[F].isin(['GCS_E','GCS_M','GCS_V']),k].drop_duplicates();ex=ex.merge(existing.assign(_present=True),on=k,how='left');ex=ex[ex._present.isna()].drop(columns='_present');x=pd.concat([x,ex],ignore_index=True)
            # All other raw values follow 03d versions, including flagged ambiguous
            # overlaps: do not infer identity of distinct specimens retrospectively.
            bp=ref.locate(a.finalized/db/'biomarkers',f'landmark_{h:02d}');hashes['biomarker_snapshots'][str(h)]=sha(bp)
            z=read(ref,score,bp,a.chunksize,KEY+[F,V,UNIT,OBS,AV]);z=validate_clocks(z,c);require(z[ID].isin(ids).all() and z[H].eq(h).all() and z[AV].le(t).all() and z[OBS].le(t).all(),'Biomarker snapshot clocks/keys');require(z[F].isin(BIO).all() and z[UNIT].eq(z[F].map(tables['bioreg'].set_index(F)[UNIT])).all(),'Biomarker units')
            bt=tables['biocov'].query('database==@db and landmark_hours==@h');count_check(z,bt,'after_patients',BIO,'04d biomarker coverage');require(z.groupby(F).size().reindex(BIO,fill_value=0).eq(bt.set_index(F).after_observations.reindex(BIO)).all(),'Biomarker observation count mismatch')
            y=s[s[H].eq(h)].set_index(ID);require(set(y.index)==set(ids) and len(y)==n,'Score eligibility keys')
            gp=ref.locate(a.scores/db,f'gcs_landmark_{h:02d}');hashes['gcs_snapshots'][str(h)]=sha(gp);gc=read(ref,score,gp,a.chunksize,KEY+[OBS,AV,'GCS']);validate_ids(gc,c);require(gc[ID].isin(ids).all() and gc[H].eq(h).all() and num(gc[OBS]).between(0,t).all() and num(gc[AV]).between(0,t).all() and num(gc[AV]).ge(num(gc[OBS])).all() and num(gc.GCS).between(3,15).all(),'GCS snapshot clocks/values');gc['GCS']=num(gc.GCS)
            checkgc=gc.groupby(ID).GCS.agg(AGGS).reindex(ids);actual=y.reindex(ids)[['GCS_cumulative_'+q for q in AGGS]].to_numpy(dtype=float);require(np.allclose(checkgc.to_numpy(dtype=float),actual,rtol=0,atol=1e-10,equal_nan=True),'04d GCS differs from 04b v2')
            require(y.SOFA.dropna().between(0,24).all() and y.SOFA_components_available.between(0,6).all() and y.SOFA.notna().eq(y.SOFA_components_available.gt(0)).all(),'SOFA proxy range/availability');st=tables['scorecov'].query('database==@db and landmark_hours==@h').set_index(F);require(y.SOFA.notna().sum()==st.loc['SOFA','patients_available'] and y.GCS_cumulative_min.notna().sum()==st.loc['GCS_cumulative_min','patients_available'],'Score coverage mismatch')
            frame=assemble(x,z,y,b.reindex(ids),o,ids,features,reg,h);allrows.append(frame)
            for col in reg.loc[reg.role.str.startswith('predictor'),'column']:
                v=frame[col];ct=int(v.notna().sum());numeric=ct>0 and pd.api.types.is_numeric_dtype(v);reports.append(dict(database=db,landmark_hours=h,column=col,eligible_patients=n,patients_available=ct,coverage_pct=100*ct/n if n else np.nan,minimum=v.min() if numeric else np.nan,median=v.median() if numeric else np.nan,maximum=v.max() if numeric else np.nan))
            lqc.append(dict(database=db,landmark_hours=h,eligible_patients=n,output_rows=len(frame),raw_active_rows=len(x),decoded_component_candidates=before_extra,decoded_component_rows_added=len(ex),biomarker_rows=len(z),gcs_rows=len(gc),sofa_available=int(y.SOFA.notna().sum()),deaths=int(frame.Mortality.sum()),missing_predictor_cells=int(frame[reg.loc[reg.role.str.startswith('predictor'),'column'].tolist()].isna().sum().sum())))
            sofa_qc.extend(dict(database=db,landmark_hours=h,components_available=int(k),patients=int(v)) for k,v in y.SOFA_components_available.value_counts().items())
            print(f'{db} {h:02d}h: {n} rows / {len(frame.columns)} columns',flush=True)
        wide=pd.concat(allrows,ignore_index=True).sort_values([PID,ID,H],kind='stable').reset_index(drop=True);require(len(wide)==man['04d']['expected_rows'][db] and not wide.duplicated([ID,H]).any(),'Final row mismatch');require(wide.groupby(ID)[TARGETS].nunique().le(1).all().all(),'Outcomes changed over landmarks');require(wide.groupby(ID)[['Age','Gender','Ethnicity','BMI_admission',STROKE]].nunique(dropna=False).le(1).all().all(),'Baseline changed over landmarks')
        check_stroke_keys(wide,c,db); subtype=subtype_report(wide,db);compare_subtypes(subtype,tables['subtypes'],db)
        path=ref.save(wide,out/f'{db}_landmark_dataset',a.format);hashes['output']=sha(path)
        # Check round-trip header and row count. No patient IDs in aggregate outputs.
        require(list(ref.header(path).values())==reg.column.tolist(),'Written schema mismatch')
        if a.format=='parquet':
            import pyarrow.parquet as pq
            require(pq.ParquetFile(path).metadata.num_rows==len(wide),'Written row count')
        else:require(len(pd.read_csv(path,usecols=[H]))==len(wide),'Written row count')
        overview=dict(database=db,cohort_patients=len(c),patients_with_landmark=wide[ID].nunique(),rows=len(wide),columns=len(wide.columns),predictor_columns=int(reg.role.str.startswith('predictor').sum()),outcome_columns=2,metadata_columns=len(META),**text_counts)
        return overview,reports,lqc,sofa_qc,hashes,subtype


    METHODS={'design':'16 cumulative landmarks; 0-3 through 0-48 hours; strict alive/in ICU eligibility; one row per stay and landmark.', 'raw':'93 common candidate concepts, min/median/mean/max over active versioned observations at each landmark. Ambiguous overlaps remain flagged upstream; no new speculative deduplication. Generic blood gases are not all arterial.', 'gcs_components':'Add valid decoded eICU v2 component values to numeric 03d ledger after exact source/time/value duplicate check. Total GCS uses independent 04b v2 snapshots; verified against 04d.', 'biomarkers':'9 time-varying biomarkers from corrected 04d snapshots, aggregate separately, never combine observations across landmarks.', 'SOFA':'One rolling up-to-24h missing-zero proxy from 04d. Not a validated clinical SOFA; early windows truncated. Sensitivity without SOFA recommended. Reference, partial and mode sensitivity scores and intervention variables excluded from predictors.', 'baseline':'One fixed retrospective baseline BMI per stay from Stage 04 policy G: weight available by 3h; height priority chart available by 3h, strictly prior OMR date, then early observation with known late storetime. Height may not have been available at prediction time. No later weight. Separate Height and Weight predictors keep original landmark availability rules. Age top-coded at 90; Gender and Ethnicity as common categories (missing remains missing); eICU admission height/weight assumed available at admission. Height first available; weight same-time median if range <=1 kg, admission weight at time zero unless an event exists at zero. No future measurements for independent dynamic predictors; BMI has the explicit retrospective height exception.', 'outcomes':'LOS is total ICU duration in days; Mortality is in-hospital binary outcome. Both targets, never predictors. IDs, landmark and stroke_type are metadata; no imputation, encoding or splitting.', 'provisional':'All 93 mapping approvals pending. 04d score and technical screening limitations inherited; keep artifacts on secure server.'}


    def run(a, ref, audit, harm, score, comm, rank, size):
        scripts=a.scripts
        setup=None;stage=None
        if rank==0:
            try:
                dirs={'02':a.events,'02a':a.audit,'03b':a.harmonized,'03d':a.input,'04a':a.biomarkers,'04b':a.scores,'04c':a.derived_audit,'04d':a.finalized};paths={k:d/(k+'_manifest.json') for k,d in dirs.items()};man={k:json.loads(v.read_text()) for k,v in paths.items()};hashes={k:sha(v) for k,v in paths.items()}
                require(all(m['complete'] for m in man.values()) and man['02']['horizon_hours']==48 and all(m['landmarks_hours']==HOURS for k,m in man.items() if k!='02'),'Upstream completeness or horizon mismatch')
                for k,sp in scripts.items():require(sha(sp)==man[k]['script_sha256'],f'{k} script SHA mismatch')
                for k in ('04b','04c','04d'):
                    for src,digest in man[k]['upstream_manifest_sha256'].items():require(hashes[src]==digest,f'{k} lineage mismatch: {src}')
                require(man['04a']['rar_primary_hours']==3 and man['04d']['expanded_common']==93,'Feature design mismatch')
                rp=a.input/'03d_feature_registry.csv';br=a.finalized/'04d_biomarker_registry.csv';require(sha(rp)==man['04a']['input_registry_sha256']==sha(a.finalized/'04d_upstream_feature_registry.csv'),'Raw registry hash');require(sha(br)==sha(a.biomarkers/'04a_biomarker_registry.csv'),'Biomarker registry hash')
                raw=pd.read_csv(rp);bio=pd.read_csv(br);features,reg=registry(raw,bio)
                elig=pd.read_csv(a.audit/'02a_landmark_eligibility.csv');elig=elig[elig[H].isin(HOURS)].set_index(['database',H]);require(len(elig)==32 and elig.index.is_unique,'Eligibility schema')
                for db in DBS:require(elig.loc[db,'eligible_strict_observation_bound'].sum()==man['04d']['expected_rows'][db],'Eligibility total')
                tables=dict(rawreg=raw,bioreg=bio,elig=elig,subtypes=pd.read_csv(a.finalized/'04_stroke_type_landmark_eligibility.csv'),dbqc=pd.read_csv(a.input/'03d_database_qc.csv').set_index('database'),rawcov=pd.read_csv(a.input/'03d_landmark_coverage.csv'),biocov=pd.read_csv(a.finalized/'04d_biomarker_coverage.csv'),scorecov=pd.read_csv(a.finalized/'04d_score_coverage.csv'))
                maps=pd.read_csv(a.input/'03d_applied_mappings.csv',dtype=str,keep_default_na=False)
                a.output=a.output.resolve();require(not a.output.exists(),'Output already exists; choose a fresh directory');a.output.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.05_',dir=a.output.parent));stage.chmod(0o700)
                with tempfile.TemporaryDirectory(dir=stage) as tmp:
                    tmp=Path(tmp);[(tmp/db).mkdir() for db in DBS];cohorts,_=harm.prepare_cohorts(ref,SimpleNamespace(input=a.events,cohorts=a.cohorts,mimic_root=a.mimic_root,eicu_root=a.eicu_root,chunksize=a.chunksize),man['02'],tmp)
                score.verify_stroke_metadata(a,ref,cohorts)
                reg.to_csv(stage/'05_column_registry.csv',index=False);shutil.copy2(rp,stage/'05_upstream_feature_registry.csv');shutil.copy2(br,stage/'05_biomarker_registry.csv');setup=(None,stage,man,hashes,cohorts,features,reg,tables,maps)
            except Exception:
                if stage:shutil.rmtree(stage,ignore_errors=True)
                setup=(traceback.format_exc(),None,None,None,None,None,None,None,None)
        if comm:setup=comm.bcast(setup,root=0)
        err,stage,man,hashes,cohorts,features,reg,tables,maps=setup
        if err:raise RuntimeError(err)
        results=[];errors=[]
        for i,db in enumerate(DBS):
            if i%size!=rank:continue
            try:results.append(run_db(a,ref,audit,score,stage,db,cohorts[db],features,reg,man,tables,maps))
            except Exception:errors.append(db+': '+traceback.format_exc())
        gathered=comm.gather((results,errors),root=0) if comm else [(results,errors)];err=None
        if rank==0:
            try:
                require(not any(e for _,e in gathered),'\n'.join(e for _,es in gathered for e in es));rr=[r for rs,_ in gathered for r in rs];require(len(rr)==2,'Missing database')
                for idx,name in [(0,'dataset_qc'),(1,'column_coverage'),(2,'landmark_qc'),(3,'sofa_completeness')]:
                    rows=[r[0] for r in rr] if idx==0 else [v for r in rr for v in r[idx]];pd.DataFrame(rows).to_csv(stage/f'05_{name}.csv',index=False)
                pd.concat([r[5] for r in rr],ignore_index=True).to_csv(stage/'05_stroke_type_landmark_eligibility.csv',index=False)
                (stage/'05_methods.json').write_text(json.dumps(METHODS,indent=2));manifest=dict(complete=True,stage='05',script_sha256=sha(Path(__file__)),upstream_manifest_sha256=hashes,mpi_ranks=size,landmarks_hours=HOURS,common_concepts=93,biomarkers=BIO,columns=len(reg),predictor_columns=int(reg.role.str.startswith('predictor').sum()),metadata_columns=META,outcomes=TARGETS,expected_rows=man['04d']['expected_rows'],provisional=True,bmi_policy=a.bmi_policy,bmi_policy_description=a.bmi_policy_description,stage04_run_summary_sha256=a.stage04_hash,format=a.format,column_registry_sha256=sha(stage/'05_column_registry.csv'),database_file_sha256={r[0]['database']:r[4] for r in rr},stroke_type_policy=STROKE_POLICY,stroke_type_landmark_audit_sha256=sha(stage/'05_stroke_type_landmark_eligibility.csv'),stage04_stroke_type_landmark_audit_sha256=a.stage04_stroke_hash)
                (stage/'05_manifest.json').write_text(json.dumps(manifest,indent=2));require(not a.output.exists(),'Output already exists');stage.rename(a.output);print('Completed:',a.output,flush=True)
            except Exception:err=traceback.format_exc();shutil.rmtree(stage,ignore_errors=True)
        if comm:err=comm.bcast(err,root=0)
        if err:raise RuntimeError(err)


    return SimpleNamespace(**{k:v for k,v in locals().items() if not k.startswith("_")})

def _validation_namespace():
    import argparse, hashlib, importlib.util, json, os, shutil, tempfile
    from pathlib import Path
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd

    DBS=('mimic','eicu'); HOURS=list(range(3,49,3)); PID='p6_patient_id'; ID='p6_stay_id'; H='landmark_hours'
    KEY=[PID,ID,H]; META=KEY+[STROKE]; TARGETS=['LOS','Mortality']; AGGS=['min','median','mean','max']


    def require(ok,msg):
        if not bool(ok): raise ValueError(msg)


    def sha(p):
        h=hashlib.sha256()
        with open(p,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        return h.hexdigest()


    def load(p,name):
        s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


    def read_json(p):return json.loads(p.read_text())


    def read_data(p,reg):
        if p.suffix=='.parquet':
            import pyarrow.parquet as pq
            schema=pq.read_schema(p).remove_metadata()
            x=pd.read_parquet(p)
            # Verify persisted types rather than silently casting a mismatched file.
            import pyarrow as pa
            types={'string':(pa.string(),pa.large_string()),'int16':(pa.int16(),),'int8':(pa.int8(),),'float64':(pa.float64(),)}
            require(schema.names==reg.column.tolist(),'Parquet column order mismatch')
            for r in reg.itertuples(index=False):require(schema.field(r.column).type in types[r.dtype],f'Parquet type mismatch: {r.column}: {schema.field(r.column).type}')
            physical={f.name:str(f.type) for f in schema}
        else:
            # CSV has no persisted numeric types. Use the declared logical schema.
            x=pd.read_csv(p,dtype=dict(zip(reg.column,reg.dtype)),keep_default_na=False,na_values=[''])
            physical={c:'CSV (no physical dtype)' for c in x.columns}
        require(x.columns.tolist()==reg.column.tolist(),'Actual column order mismatch')
        for r in reg.itertuples(index=False):
            if r.dtype=='string':require(pd.api.types.is_string_dtype(x[r.column].dtype),f'Logical string mismatch: {r.column}')
            else:require(str(x[r.column].dtype)==r.dtype,f'Logical dtype mismatch: {r.column}: {x[r.column].dtype}')
        return x,physical


    def summarize(s):
        a=s.dropna(); n=len(a)
        result={'nonmissing':n,'missing':len(s)-n,'coverage_pct':100*n/len(s) if len(s) else np.nan,'distinct_nonmissing':a.nunique()}
        if pd.api.types.is_numeric_dtype(s.dtype):
            result.update(minimum=a.min() if n else np.nan,q1=a.quantile(.25) if n else np.nan,median=a.median() if n else np.nan,q3=a.quantile(.75) if n else np.nan,maximum=a.max() if n else np.nan,mean=a.mean() if n else np.nan,sd=a.std() if n>1 else np.nan)
        return result


    def validate_core(x,reg,c,o,elig,qc,cov,db,expected):
        """Independent checks against reconstructed cohort and original outcomes."""
        pred=reg.loc[reg.role.str.startswith('predictor'),'column'].tolist()
        require(len(x)==expected and not x[META+TARGETS].isna().any().any(),'Row count or missing keys/outcomes')
        require(not x.duplicated([ID,H]).any() and not x.duplicated([PID,H]).any(),'Duplicate patient/stay landmark')
        require(x[H].isin(HOURS).all(),'Unexpected landmark')
        require(x.Mortality.isin([0,1]).all() and np.isfinite(x.LOS).all() and x.LOS.gt(x[H]/24).all(),'Invalid outcomes')
        require(c[ID].is_unique and c[PID].is_unique,'Cohort not unique')
        cc=c.set_index(ID); oo=o.set_index(ID)
        require(oo.index.is_unique and set(oo.index)==set(cc.index),'Original outcome keys mismatch')
        require(x[ID].map(cc[PID]).astype('string').eq(x[PID].astype('string')).fillna(False).all(),'Patient/stay mismatch')
        require(np.allclose(x.LOS,x[ID].map(oo.LOS),rtol=0,atol=1e-10) and x.Mortality.eq(x[ID].map(oo.Mortality)).all(),'Outcomes differ from source')
        require(x.groupby(ID)[TARGETS].nunique().eq(1).all().all(),'Outcome changed within stay')
        check_stroke_keys(x,cc,db)
        require(x.groupby(ID)[['Age','Gender','Ethnicity','BMI_admission',STROKE]].nunique(dropna=False).le(1).all().all(),'Baseline demographics changed')
        numcols=reg.loc[reg.dtype.ne('string'),'column'].tolist();require(not np.isinf(x[numcols].to_numpy(dtype=float)).any(),'Infinite numeric values')
        for f,r in reg.groupby('concept',sort=False):
            if set(r.aggregation)!=set(AGGS):continue
            names={v.aggregation:v.column for v in r.itertuples(index=False)}
            z=x[[names[a] for a in AGGS]];n=z.notna().sum(axis=1)
            require(n.isin([0,4]).all(),f'Partial aggregate set: {f}')
            a,b,d,e=(z[names[t]] for t in AGGS);tol=1e-9+1e-10*np.maximum(a.abs(),e.abs())
            require((n.eq(0)|((a<=b+tol)&(b<=e+tol)&(a<=d+tol)&(d<=e+tol))).all(),f'Aggregate ordering: {f}')
        for concept,lo,hi in [('Age',0,90),('Height',100,250),('Weight',2,500),('GCS',3,15),('GCS_E',1,4),('GCS_M',1,6),('GCS_V',1,5),('SOFA',0,24),('BMI',5,150)]:
            for col in reg.loc[reg.concept.eq(concept),'column']:
                require(x[col].dropna().between(lo,hi).all(),f'Upstream technical range violation: {col}')
        require(x.SOFA.dropna().mod(1).eq(0).all(),'Non-integer SOFA')
        for col in ['PP_NIBP_min','PP_ART_min']:require(x[col].dropna().gt(0).all(),f'Nonpositive PP: {col}')
        out=[]; coverage=[]; group_stats=[]; cat=[]
        for h in HOURS:
            g=x[x[H].eq(h)];n=len(g); ids=set(cc.index[cc._eligible_end.gt(h*60)])
            require(set(g[ID])==ids,f'{db} {h}h exact eligibility keys mismatch')
            require(n==elig.at[(db,h),'eligible_strict_observation_bound']==qc.at[(db,h),'output_rows']==qc.at[(db,h),'eligible_patients'],f'{db} {h}h count mismatch')
            missing=int(g[pred].isna().sum().sum());require(missing==qc.at[(db,h),'missing_predictor_cells'] and int(g.Mortality.sum())==qc.at[(db,h),'deaths'] and int(g.SOFA.notna().sum())==qc.at[(db,h),'sofa_available'],f'{db} {h}h summary mismatch')
            s=g.LOS;out.append(dict(database=db,landmark_hours=h,patients=n,deaths=int(g.Mortality.sum()),mortality_pct=100*g.Mortality.mean(),missing_predictor_cells=missing,missing_pct=100*missing/(n*len(pred)),los_median=s.median(),los_q1=s.quantile(.25),los_q3=s.quantile(.75),los_mean=s.mean(),los_max=s.max()))
            for col in pred:
                v=summarize(g[col]); prior=cov.loc[(db,h,col)]
                require(v['nonmissing']==prior.patients_available and n==prior.eligible_patients,f'{db} {h}h {col} coverage mismatch')
                if pd.api.types.is_numeric_dtype(g[col].dtype):
                    for k in ('minimum','median','maximum'):require(np.isclose(v[k],prior[k],rtol=1e-10,atol=1e-9,equal_nan=True),f'{db} {h}h {col} {k} mismatch')
                coverage.append(dict(database=db,landmark_hours=h,column=col,eligible_patients=n,**v))
            # Descriptive comparisons within a landmark (one row per patient).
            for mortality,gg in g.groupby('Mortality'):
                for col in ['LOS']+pred:
                    group_stats.append(dict(database=db,landmark_hours=h,mortality=int(mortality),column=col,patients=len(gg),**summarize(gg[col])))
                for col in ['Gender','Ethnicity']:
                    for level,count in gg[col].astype('string').fillna('<MISSING>').value_counts().items():cat.append(dict(database=db,landmark_hours=h,mortality=int(mortality),column=col,category=level,patients=int(count),group_patients=len(gg)))
        return pd.DataFrame(out),pd.DataFrame(coverage),pd.DataFrame(group_stats),pd.DataFrame(cat)


    def inventory(x,reg,physical,db):
        rows=[]
        for col in reg.loc[reg.role.str.startswith('predictor'),'column']:
            s=x[col];row=dict(database=db,column=col,actual_dtype=str(s.dtype),physical_dtype=physical[col],rows=len(x),patients_with_any_value=x.loc[s.notna(),PID].nunique(),**summarize(s))
            row['all_missing']=row['nonmissing']==0;row['constant_nonmissing']=row['distinct_nonmissing']==1;rows.append(row)
        return reg.merge(pd.DataFrame(rows),on='column',how='inner',validate='one_to_one')


    def correlations(x,pred,h,threshold,min_pairs,db):
        cols=[c for c in pred if pd.api.types.is_numeric_dtype(x[c].dtype)]
        z=x.loc[x[H].eq(h),cols]; corr=z.corr(method='pearson',min_periods=min_pairs);mask=z.notna().to_numpy(dtype=np.int32);pairs=mask.T@mask
        i,j=np.where(np.triu(np.abs(corr.to_numpy())>=threshold,k=1));return pd.DataFrame([dict(database=db,landmark_hours=h,feature_a=cols[a],feature_b=cols[b],pearson_r=corr.iat[a,b],paired_patients=int(pairs[a,b])) for a,b in zip(i,j)],columns=['database','landmark_hours','feature_a','feature_b','pearson_r','paired_patients'])


    def run(a, ref, harm, agg, score):
        m=read_json(a.input/'05_manifest.json');m2=read_json(a.events/'02_manifest.json');m2a=read_json(a.audit/'02a_manifest.json')
        require(m['complete'] and m['stage']=='05' and m['landmarks_hours']==HOURS and set(m['expected_rows'])==set(DBS) and m['columns']==428 and m['predictor_columns']==422 and m['metadata_columns']==META and m['outcomes']==TARGETS,'Unexpected stage 05 design')
        require(m2['complete'] and m2a['complete'] and sha(a.events/'02_manifest.json')==m['upstream_manifest_sha256']['02'] and sha(a.audit/'02a_manifest.json')==m['upstream_manifest_sha256']['02a'],'Upstream manifest mismatch')
        require(sha(a.script_05)==m['script_sha256'] and sha(a.script_02)==m2['script_sha256'],'Script SHA mismatch')
        # Verify the helper against the original 03b manifest.
        hpath=a.harmonized/'03b_manifest.json';hm=read_json(hpath)
        require(sha(hpath)==m['upstream_manifest_sha256']['03b'] and sha(a.script_03b)==hm['script_sha256'],'03b provenance mismatch')
        regpath=a.input/'05_column_registry.csv';require(sha(regpath)==m['column_registry_sha256'],'Column registry hash mismatch');reg=pd.read_csv(regpath,keep_default_na=False)
        require(len(reg)==428 and reg.column.is_unique,'Registry shape mismatch');pred=reg.loc[reg.role.str.startswith('predictor'),'column'].tolist();require(len(pred)==422 and reg.loc[reg.role.eq('metadata'),'column'].tolist()==META and reg.loc[reg.role.eq('outcome'),'column'].tolist()==TARGETS and set(reg.role)=={'metadata','outcome','predictor','predictor_candidate_sofa'} and reg.loc[reg.role.eq('predictor_candidate_sofa'),'column'].tolist()==['SOFA'],'Registry roles mismatch')
        # Recreate the registry from its actual upstream feature and biomarker lists.
        _,expected_reg=agg.registry(pd.read_csv(a.input/'05_upstream_feature_registry.csv'),pd.read_csv(a.input/'05_biomarker_registry.csv'))
        require(expected_reg.fillna('').astype(str).equals(reg.astype(str)),'Rebuilt registry mismatch')
        elig=pd.read_csv(a.audit/'02a_landmark_eligibility.csv');elig=elig[elig[H].isin(HOURS)].set_index(['database',H]);qc=pd.read_csv(a.input/'05_landmark_qc.csv').set_index(['database',H]);cov=pd.read_csv(a.input/'05_column_coverage.csv').set_index(['database',H,'column']);require(len(elig)==len(qc)==32 and len(cov)==32*422 and elig.index.is_unique and qc.index.is_unique and cov.index.is_unique,'Invalid QC keys')
        a.output=a.output.resolve();require(not a.output.exists(),'Output already exists');a.output.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.06_',dir=a.output.parent));stage.chmod(0o700)
        try:
            with tempfile.TemporaryDirectory(dir=stage) as tmp:
                tmp=Path(tmp);[(tmp/db).mkdir() for db in DBS];cohorts,_=harm.prepare_cohorts(ref,SimpleNamespace(input=a.events,cohorts=a.cohorts,mimic_root=a.mimic_root,eicu_root=a.eicu_root,chunksize=a.chunksize),m2,tmp)
            inv=[];reports=[];covers=[];groups=[];cats=[];cors=[];overview=[];hashes={};schemas={};bmi_reports=[];subtypes=[]
            m4=read_json(a.finalized/'04d_manifest.json');s4=read_json(a.finalized/'04_run_summary.json')
            require(sha(a.finalized/'04_run_summary.json')==m['stage04_run_summary_sha256'] and sha(a.finalized/'04d_manifest.json')==m['upstream_manifest_sha256']['04d'], 'Stage 04 lineage changed')
            expected_subtype=a.finalized/'04_stroke_type_landmark_eligibility.csv'; agg_subtype=a.input/'05_stroke_type_landmark_eligibility.csv'
            require(sha(expected_subtype)==s4['stroke_type_landmark_audit_sha256']==m['stage04_stroke_type_landmark_audit_sha256'] and sha(agg_subtype)==m['stroke_type_landmark_audit_sha256'],'Stroke report lineage mismatch')
            expected_subtypes=pd.read_csv(expected_subtype);compare_subtypes(pd.read_csv(agg_subtype),expected_subtypes)
            require(m['expected_rows']==s4['expected_rows']==m4['expected_rows'],'Row totals differ from Stage 04')
            bmi_cov_path=a.finalized/'04_bmi_admission_landmark_coverage.csv'
            require(sha(bmi_cov_path)==s4['bmi_landmark_coverage_sha256'],'BMI coverage hash mismatch')
            bmi_cov=pd.read_csv(bmi_cov_path).set_index(['database',H])
            require(bmi_cov.index.is_unique and set(bmi_cov.index)=={(db,h) for db in DBS for h in HOURS},'BMI report keys mismatch')
            for db in DBS:
                path=ref.locate(a.input/db,f'{db}_landmark_dataset');require(sha(path)==m['database_file_sha256'][db]['output'],f'{db} output SHA mismatch');x,physical=read_data(path,reg);schemas[db]=physical
                o_path=ref.locate(a.events/db,'outcomes');require(sha(o_path)==m['database_file_sha256'][db]['outcomes'],f'{db} outcome SHA mismatch');o=ref.small(o_path,a.chunksize).rename(columns={'los':'LOS','mortality':'Mortality'});o['LOS']=pd.to_numeric(o.LOS);o['Mortality']=pd.to_numeric(o.Mortality)
                c=cohorts[db];r,cv,gs,ct=validate_core(x,reg,c,o,elig,qc,cov,db,m['expected_rows'][db]);reports.append(r);covers.append(cv);groups.append(gs);cats.append(ct)
                st=subtype_report(x,db);compare_subtypes(st,expected_subtypes,db);subtypes.append(st)
                bmi_reports.extend(validate_fixed_bmi(x,c,db,ref,score,a,m,m4,bmi_cov))
                f=inventory(x,reg,physical,db);inv.append(f);f.to_csv(stage/f'06_{db}_features.csv',index=False);(stage/f'06_{db}_feature_names.txt').write_text('\n'.join(f.column)+'\n');cors.append(correlations(x,pred,a.correlation_hour,a.correlation_threshold,a.min_pairs,db))
                unique=x.drop_duplicates(ID);overview.append(dict(database=db,cohort_patients=len(c),patients=len(unique),rows=len(x),columns=len(x.columns),predictors=len(pred),deaths=int(unique.Mortality.sum()),mortality_pct=100*unique.Mortality.mean(),los_median=unique.LOS.median(),los_q1=unique.LOS.quantile(.25),los_q3=unique.LOS.quantile(.75),missing_predictor_pct=100*x[pred].isna().to_numpy().mean(),all_missing_features=int(f.all_missing.sum()),constant_nonmissing_features=int(f.constant_nonmissing.sum())))
                hashes[db]={'stage05_dataset_sha256':sha(path)}
                if a.export_feature_matrices:
                    # Preserve exact row order; keys and outcomes are separate.
                    private=stage/'private_datasets'/db;private.mkdir(parents=True,mode=0o700);files={'features':x[pred],'keys':x[META],'outcomes':x[TARGETS]}
                    for k,data in files.items():
                        dest=private/f'{db}_{k}.parquet';data.to_parquet(dest,index=False,compression='zstd');dest.chmod(0o600);hashes[db][k+'_sha256']=sha(dest)
                print(f'{db}: validated {len(x):,} rows and extracted {len(pred)} predictors',flush=True)
                del x
            require(schemas['mimic']==schemas['eicu'],'Cross-database physical schema mismatch')
            left,right=inv;require(left.column.tolist()==right.column.tolist()==pred,'Feature names/order mismatch')
            comp=left[['column','concept','unit','aggregation','role']].copy()
            for db,f in zip(DBS,inv):
                for k in ['coverage_pct','nonmissing','missing','distinct_nonmissing','patients_with_any_value','all_missing','constant_nonmissing']:comp[db+'_'+k]=f[k].to_numpy()
            comp['coverage_difference_eicu_minus_mimic_pp']=comp.eicu_coverage_pct-comp.mimic_coverage_pct;comp.to_csv(stage/'06_feature_comparison.csv',index=False)
            cv=pd.concat(covers,ignore_index=True);piv=cv.pivot(index=[H,'column'],columns='database',values='coverage_pct').reset_index();piv['difference_eicu_minus_mimic_pp']=piv.eicu-piv.mimic;piv.to_csv(stage/'06_feature_comparison_by_landmark.csv',index=False)
            for name,data in [('dataset_summary',pd.DataFrame(overview)),('landmark_validation',pd.concat(reports)),('feature_coverage',cv),('survivor_comparison',pd.concat(groups)),('categorical_comparison',pd.concat(cats)),('high_correlations',pd.concat(cors))]:data.to_csv(stage/f'06_{name}.csv',index=False)
            pd.DataFrame(bmi_reports).to_csv(stage/'06_bmi_validation.csv',index=False)
            pd.concat(subtypes,ignore_index=True).to_csv(stage/'06_stroke_type_landmark_eligibility.csv',index=False)
            shutil.copy2(regpath,stage/'06_column_registry.csv');(stage/'06_common_feature_names.txt').write_text('\n'.join(pred)+'\n')
            manifest=dict(complete=True,stage='06',script_sha256=sha(Path(__file__)),stage05_manifest_sha256=sha(a.input/'05_manifest.json'),column_registry_sha256=sha(regpath),databases=hashes,expected_rows=m['expected_rows'],predictors=422,columns=428,metadata_columns=META,stroke_type_policy=STROKE_POLICY,stroke_type_landmark_audit_sha256=sha(stage/'06_stroke_type_landmark_eligibility.csv'),provisional=True,bmi_policy=m['bmi_policy'],stage04_run_summary_sha256=m['stage04_run_summary_sha256'],bmi_validation_sha256=sha(stage/'06_bmi_validation.csv'),correlation_hour=a.correlation_hour,correlation_threshold=a.correlation_threshold,min_pairs=a.min_pairs,private_matrices=a.export_feature_matrices,notes=['No feature selection or fitting. External cohort summaries are descriptive only.','Exact patient-landmark eligibility rebuilt from Stage 01/02; aggregate validation does not independently replay all event clocks.','SOFA remains an estimated candidate; all mapping and clinical limitations inherited.','Survivor statistics by landmark are descriptive and not independent across landmarks.','Private matrices are aligned by row position; keys and outcomes are separate. Do not upload.'])
            (stage/'06_manifest.json').write_text(json.dumps(manifest,indent=2));require(not a.output.exists(),'Output already exists');stage.rename(a.output);print('Completed:',a.output)
        except BaseException:
            shutil.rmtree(stage,ignore_errors=True);raise


    return SimpleNamespace(**{k:v for k,v in locals().items() if not k.startswith("_")})

def _publication_namespace():
    import argparse
    import hashlib
    import json
    import os
    import shutil
    import tempfile
    from pathlib import Path

    import pandas as pd
    from pandas.testing import assert_frame_equal

    KEY = ['p6_patient_id', 'p6_stay_id', 'landmark_hours']
    TARGET = ['LOS', 'Mortality']
    HOURS = list(range(3, 49, 3))
    META = KEY + [STROKE]
    NAMES = {'mimic': 'MIMIC_Dataset', 'eicu': 'eICU_Dataset'}


    def require(ok, message):
        if not ok:
            raise ValueError(message)


    def sha(path):
        h = hashlib.sha256()
        with Path(path).open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()


    def load_json(path):
        return json.loads(Path(path).read_text(encoding='utf-8'))


    def registry_order(reg):
        require(len(reg) == 428 and reg.column.is_unique, 'Expected 428 unique columns')
        require(set(reg.role) == {'metadata', 'predictor', 'predictor_candidate_sofa', 'outcome'}, 'Unexpected registry roles')
        require(reg.loc[reg.role.eq('metadata'), 'column'].tolist() == META, 'Metadata mismatch')
        require(reg.loc[reg.role.eq('outcome'), 'column'].tolist() == TARGET, 'Outcome mismatch')
        require(reg.loc[reg.role.eq('predictor_candidate_sofa'), 'column'].tolist() == ['SOFA'], 'SOFA role mismatch')
        pred = reg.loc[reg.role.str.startswith('predictor'), 'column'].tolist()
        require(len(pred) == 422, 'Expected 422 predictors')
        require(set(reg.dtype) <= {'string', 'int8', 'int16', 'float64'}, 'Unexpected logical types')
        return META + pred + TARGET, pred


    def check_frame(df, reg, expected_rows):
        require(df.columns.is_unique and set(df.columns) == set(reg.column), 'Unexpected columns')
        require(len(df) == expected_rows, 'Unexpected row count')
        for r in reg.itertuples(index=False):
            require(str(df[r.column].dtype) == r.dtype, f'Dtype mismatch: {r.column}: {df[r.column].dtype}')
        require(not df[META + TARGET].isna().any().any(), 'Missing metadata or outcomes')
        require(not df[KEY[:2]].eq('').any().any(), 'Empty patient/stay identifier')
        require(not df.duplicated([KEY[0], KEY[2]]).any(), 'Duplicate patient landmark')
        require(not df.duplicated([KEY[1], KEY[2]]).any(), 'Duplicate stay landmark')
        require(df[KEY[2]].isin(HOURS).all(), 'Unexpected landmark')
        require(df.Mortality.isin([0, 1]).all() and df.LOS.gt(df[KEY[2]] / 24).all(), 'Invalid outcome')
        require(df.groupby(KEY[0])[KEY[1]].nunique().eq(1).all(), 'Multiple stays per patient')
        require(df.groupby(KEY[1])[KEY[0]].nunique().eq(1).all(), 'Multiple patients per stay')
        require(df.groupby(KEY[0])[TARGET].nunique().eq(1).all().all(), 'Outcomes changed within patient')
        require(df[STROKE].isin(STROKE_TYPES).all() and df.groupby(KEY[1])[STROKE].nunique(dropna=False).eq(1).all(),'Invalid or changing stroke_type')
        for c in reg.loc[reg.dtype.eq('string'), 'column']:
            require(not df[c].eq('').fillna(False).any(), f'Empty string cannot round-trip distinctly from missing CSV: {c}')


    def arrange(df, reg, expected_rows):
        """Preserve all columns and values; sort only by the three keys."""
        check_frame(df, reg, expected_rows)
        cols, _ = registry_order(reg)
        sorted_df = df.loc[:, cols].sort_values(KEY, ascending=True, kind='stable').reset_index(drop=True)
        # Compare independently using the unique composite key, not row positions.
        a = df.set_index(KEY).sort_index().reindex(columns=cols[len(KEY):])
        b = sorted_df.set_index(KEY).sort_index()
        assert_frame_equal(a, b, check_exact=True, check_dtype=True)
        require(pd.MultiIndex.from_frame(sorted_df[KEY]).is_monotonic_increasing, 'Key sort failed')
        return sorted_df


    def write_csv_checked(df, path, reg):
        """CSV has no intrinsic schema: re-read with declared types and round-trip parser."""
        df.to_csv(path, index=False, encoding='utf-8', na_rep='', lineterminator='\n')
        reread = pd.read_csv(path, dtype=dict(zip(reg.column, reg.dtype)),
                             keep_default_na=False, na_values=[''], float_precision='round_trip')
        assert_frame_equal(df, reread, check_exact=True, check_dtype=True)


    def physical_schema(path, reg):
        import pyarrow as pa
        import pyarrow.parquet as pq
        schema = pq.read_schema(path).remove_metadata()
        types = {'string': (pa.string(), pa.large_string()), 'float64': (pa.float64(),),
                 'int16': (pa.int16(),), 'int8': (pa.int8(),)}
        require(schema.names == reg.column.tolist(), f'Physical column order mismatch: {path.name}')
        for r in reg.itertuples(index=False):
            require(schema.field(r.column).type in types[r.dtype], f'Physical dtype mismatch: {r.column}')
        return schema


    def write_parquet_checked(df, path, reg, original_schema):
        df.to_parquet(path, engine='pyarrow', index=False, compression='snappy')
        schema = physical_schema(path, reg)
        require(all(schema.field(c).type == original_schema.field(c).type for c in schema.names), 'Parquet physical dtype changed')
        assert_frame_equal(df, pd.read_parquet(path, engine='pyarrow'), check_exact=True, check_dtype=True)
        return schema


    def check_landmarks(df, pred, qc, db):
        """Compare counts, deaths and missingness against the completed validation."""
        report = []
        for h in HOURS:
            g = df.loc[df.landmark_hours.eq(h)]
            r = qc.loc[(db, h)]
            missing = int(g[pred].isna().sum().sum())
            deaths = int(g.Mortality.sum())
            require(len(g) == int(r.patients) and deaths == int(r.deaths) and missing == int(r.missing_predictor_cells), f'{db} {h}h validation counts changed')
            report.append({'database': db, 'landmark_hours': h, 'rows': len(g), 'deaths': deaths, 'missing_predictor_cells': missing})
        return report


    def run(a):
        import pyarrow  # Fail before creating output if the Parquet engine is missing.
        m5path = a.input / '05_manifest.json'
        m6path = a.validation / '06_manifest.json'
        m5, m6 = load_json(m5path), load_json(m6path)
        require(m5.get('complete') is True and m5.get('stage') == '05', 'Stage 05 incomplete')
        require(m6.get('complete') is True and m6.get('stage') == '06', 'Stage 06 incomplete')
        require(sha(m5path) == m6['stage05_manifest_sha256'], 'Stage 05/06 chain mismatch')
        require(sha(a.script_05) == m5['script_sha256'] and sha(a.script_06) == m6['script_sha256'], 'Stage 05/06 script SHA mismatch')
        require(m5['format'] == 'parquet' and m5['landmarks_hours'] == HOURS and m5['metadata_columns'] == m6['metadata_columns'] == META and m5['outcomes'] == TARGET, 'Stage 05 design mismatch')
        require(m5['expected_rows'] == m6['expected_rows'] and set(m5['expected_rows'])==set(DBS) and m5['columns'] == m6['columns'] == 428 and m5['predictor_columns'] == m6['predictors'] == 422, 'Unexpected dataset design')
        r5 = a.input / '05_column_registry.csv'
        r6 = a.validation / '06_column_registry.csv'
        require(sha(r5) == sha(r6) == m5['column_registry_sha256'] == m6['column_registry_sha256'], 'Registry SHA mismatch')
        reg = pd.read_csv(r6, keep_default_na=False)
        cols, pred = registry_order(reg)
        for name in ['common', 'mimic', 'eicu']:
            require((a.validation / f'06_{name}_feature_names.txt').read_text(encoding='utf-8').splitlines() == pred, f'{name} predictor list mismatch')
        final_reg = reg.set_index('column').loc[cols].reset_index()
        qc = pd.read_csv(a.validation / '06_landmark_validation.csv').set_index(['database', 'landmark_hours'])
        expected_rows=m5['expected_rows']
        require(qc.index.is_unique and set(qc.index) == {(db, h) for db in DBS for h in HOURS}, 'Invalid stage 06 landmark QC')
        for db in DBS: require(int(qc.loc[db,'patients'].sum())==expected_rows[db],'Publication row totals mismatch')
        st5=a.input/'05_stroke_type_landmark_eligibility.csv';st6=a.validation/'06_stroke_type_landmark_eligibility.csv'
        require(sha(st5)==m5['stroke_type_landmark_audit_sha256'] and sha(st6)==m6['stroke_type_landmark_audit_sha256'],'Subtype report hash mismatch')
        expected_subtypes=pd.read_csv(st6);compare_subtypes(pd.read_csv(st5),expected_subtypes)
        a.output = a.output.resolve()
        require(not a.output.exists(), 'Output already exists; choose a new directory')
        a.output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.07_', dir=a.output.parent))
        staging.chmod(0o700)
        try:
            final_reg.to_csv(staging / 'column_registry.csv', index=False)
            (staging / 'feature_names.txt').write_text('\n'.join(pred) + '\n', encoding='utf-8')
            (staging / 'all_column_names.txt').write_text('\n'.join(cols) + '\n', encoding='utf-8')
            summary, landmark_rows, files, schemas, subtypes = [], [], {}, {}, []
            for db, expected in expected_rows.items():
                src = a.input / db / f'{db}_landmark_dataset.parquet'
                source_hash = sha(src)
                require(source_hash == m5['database_file_sha256'][db]['output'] == m6['databases'][db]['stage05_dataset_sha256'], f'{db} source SHA mismatch')
                orig_schema = physical_schema(src, reg)
                original = pd.read_parquet(src, engine='pyarrow')
                final = arrange(original, reg, expected)
                changed = not original[KEY].reset_index(drop=True).equals(final[KEY])
                del original
                patients = final[KEY[0]].nunique()
                deaths = int(final.drop_duplicates(KEY[0]).Mortality.sum())
                require(patients == int(qc.at[(db,HOURS[0]),'patients']) and deaths == int(qc.at[(db,HOURS[0]),'deaths']), f'{db} patient/death count mismatch')
                st=subtype_report(final,db);compare_subtypes(st,expected_subtypes,db);subtypes.append(st)
                landmark_rows.extend(check_landmarks(final, pred, qc, db))
                parquet = staging / (NAMES[db] + '.parquet')
                csv = staging / (NAMES[db] + '.csv')
                schemas[db] = write_parquet_checked(final, parquet, final_reg, orig_schema)
                write_csv_checked(final, csv, final_reg)
                require(sha(src) == source_hash, f'{db} source changed during finalization')
                files[db] = {'source_sha256': source_hash, 'parquet': parquet.name, 'parquet_sha256': sha(parquet), 'csv': csv.name, 'csv_sha256': sha(csv)}
                summary.append({'database': db, 'rows': len(final), 'columns': len(cols), 'predictors': len(pred), 'patients': patients, 'deaths': deaths, 'missing_predictor_cells': int(final[pred].isna().sum().sum()), 'row_order_changed': changed, 'column_order_changed': reg.column.tolist() != cols, 'parquet_exact_roundtrip': True, 'csv_exact_roundtrip': True})
                print(f'{db}: {len(final):,} rows x {len(cols)} columns; exact round-trip verified', flush=True)
                del final
            require(schemas['mimic'].equals(schemas['eicu'], check_metadata=False), 'Final physical schemas differ')
            pd.DataFrame(summary).to_csv(staging / '07_dataset_summary.csv', index=False)
            pd.DataFrame(landmark_rows).to_csv(staging / '07_landmark_qc.csv', index=False)
            pd.concat(subtypes,ignore_index=True).to_csv(staging/'07_stroke_type_landmark_eligibility.csv',index=False)
            manifest = {'complete': True, 'stage': '07', 'script_sha256': sha(Path(__file__)), 'stage05_manifest_sha256': sha(m5path), 'stage06_manifest_sha256': sha(m6path), 'column_registry_sha256': sha(staging / 'column_registry.csv'), 'feature_names_sha256': sha(staging / 'feature_names.txt'), 'all_column_names_sha256': sha(staging / 'all_column_names.txt'), 'expected_rows': expected_rows, 'metadata_columns': META, 'stroke_type_policy': STROKE_POLICY, 'stroke_type_landmark_audit_sha256':sha(staging/'07_stroke_type_landmark_eligibility.csv'), 'columns': len(cols), 'predictors': len(pred), 'sort_keys': KEY, 'sort_ascending': True, 'id_sort': 'lexicographic strings', 'outcomes': TARGET, 'provisional': bool(m5['provisional'] or m6['provisional']), 'bmi_policy':m5['bmi_policy'], 'bmi_policy_description':m5['bmi_policy_description'], 'stage04_run_summary_sha256':m5['stage04_run_summary_sha256'], 'databases': files, 'reports': {n: sha(staging / n) for n in ['07_dataset_summary.csv', '07_landmark_qc.csv','07_stroke_type_landmark_eligibility.csv']}, 'notes': ['Full datasets retained, no imputation, encoding, selection, split or value changes.', 'CSV missing values are empty fields; use registry dtypes and float_precision=round_trip.', 'SOFA and mapping limitations inherited from validated upstream stages.', 'Dataset files contain private patient-level data; do not upload.']}
            (staging / '07_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
            require(not a.output.exists(), 'Output already exists')
            staging.rename(a.output)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        print('Completed:', a.output)


    return SimpleNamespace(**{k:v for k,v in locals().items() if not k.startswith("_")})


AGGREGATE = _aggregation_namespace()
VALIDATE = _validation_namespace()
PUBLISH = _publication_namespace()


def preflight(a,ref,score):
    # Use the same upstream validation implementation as the scientific Stage 04.
    upstream,stage03_hash=score.validate_upstream(a,ref)
    s4p=a.finalized/'04_run_summary.json'; s4=read_json(s4p)
    require(s4['complete'] is True and s4['stage']=='04' and s4['landmarks_hours']==HOURS and set(s4['expected_rows'])==set(DBS),'Stage 04 design mismatch')
    require(s4['script_sha256']==sha(a.script_04),'Stage 04 script hash mismatch: supply --script-04 with the exact archived generating version')
    require(s4['upstream_manifest_sha256']==upstream and s4['stage03_run_summary_sha256']==stage03_hash,'Stage 04 upstream lineage mismatch')
    require(s4['bmi_policy']==BMI_POLICY and s4['expanded_common']==93 and s4['gcs_version']=='04b_v2','Unexpected Stage 04 feature design')
    paths={'04a':a.biomarkers/'04a_manifest.json','04b':a.scores/'04b_manifest.json','04c':a.derived_audit/'04c_manifest.json','04d':a.finalized/'04d_manifest.json'}
    hashes=dict(upstream); manifests={}
    for k,p in paths.items():
        hashes[k]=sha(p);m=read_json(p);manifests[k]=m
        require(m['complete'] is True and m['stage']==k and m['script_sha256']==s4['script_sha256'] and m['landmarks_hours']==HOURS,f'{k}: manifest mismatch')
        require(hashes[k]==s4['manifests'][k]['sha256'] and p.resolve()==(a.finalized/s4['manifests'][k]['path']).resolve(),f'{k}: summary mismatch')
    for k in ('04b','04c','04d'):
        for src,digest in manifests[k]['upstream_manifest_sha256'].items():require(hashes[src]==digest,f'{k}: lineage mismatch {src}')
        require(manifests[k]['expected_rows']==s4['expected_rows'],f'{k}: row totals mismatch')
    m4=manifests['04d'];ma=manifests['04a']
    require(ma['bmi_policy']==m4['bmi_policy']==BMI_POLICY and [m4['bmi_min'],m4['bmi_max']]==[5.,150.],'BMI policy/bounds mismatch')
    for k in ('02','02a','03d'):require(ma['stage'+k+'_manifest_sha256']==upstream[k],f'04a lineage mismatch {k}')
    require(ma['harmonize_script_sha256']==sha(a.script_03),'04a harmonization script mismatch')
    for fn,key in [('04_bmi_source_coverage.csv','bmi_source_coverage_sha256'),('04_bmi_admission_landmark_coverage.csv','bmi_landmark_coverage_sha256')]:require(sha(a.finalized/fn)==s4[key],f'BMI report changed: {fn}')
    el=pd.read_csv(a.audit/'02a_landmark_eligibility.csv');el=el[el[H].isin(HOURS)]
    require(not el.duplicated(['database',H]).any() and set(zip(el.database,el[H]))=={(db,h) for db in DBS for h in HOURS},'Upstream eligibility keys')
    require(el.groupby('database').eligible_strict_observation_bound.sum().to_dict()==s4['expected_rows'],'Stage 04 row totals differ from Stage 02')
    st=a.finalized/'04_stroke_type_landmark_eligibility.csv'
    require(sha(st)==s4['stroke_type_landmark_audit_sha256'],'Stage 04 subtype report hash mismatch')
    prior=pd.read_csv(a.input/'03d_stroke_type_landmark_eligibility.csv');prior=prior[prior[H].isin(HOURS)]
    compare_subtypes(pd.read_csv(st),prior)
    require(set(s4['landmark_scores_sha256'])==set(DBS),'Stage 04 score hash keys')
    for db in DBS:
        require(sha(ref.locate(a.finalized/db,'landmark_scores'))==s4['landmark_scores_sha256'][db],f'{db}: Stage 04 score hash mismatch')
        require(sha(ref.locate(a.finalized/db,'bmi_admission'))==m4['bmi_admission_sha256'][db],f'{db}: BMI file hash mismatch')
        require(sha(ref.locate(a.biomarkers/db,'bmi_admission'))==ma['bmi_admission_sha256'][db],f'{db}: original BMI file hash mismatch')
        require(sha(a.biomarkers/db/'bmi_source_metadata.json')==ma['bmi_source_metadata_sha256'][db],f'{db}: BMI source metadata hash mismatch')
    return s4,sha(s4p)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','events','cohorts','derived','output'):p.add_argument('--'+k,type=Path,required=True)
    for k,n in [('02','02_extract_p6_events.py'),('03','03_harmonize_p6_events.py'),('04','04_compute_p6_derived_features.py')]:p.add_argument('--script-'+k,type=Path,default=Path(__file__).with_name(n))
    p.add_argument('--mimic-root',type=Path,default=Path('/home/ddimopoulos/Datasets/00_Datasets/mimic-iv-3_1'))
    p.add_argument('--eicu-root',type=Path,default=Path('/home/ddimopoulos/Datasets/00_Datasets/eicu-2_0'))
    p.add_argument('--chunksize',type=int,default=250000)
    p.add_argument('--format',choices=['parquet'],default='parquet',help='Intermediate format; final CSV and Parquet both verified')
    p.add_argument('--use-provisional',action='store_true')
    p.add_argument('--export-feature-matrices',action='store_true')
    p.add_argument('--correlation-hour',type=int,choices=HOURS,default=24)
    p.add_argument('--correlation-threshold',type=float,default=.95)
    p.add_argument('--min-pairs',type=int,default=100)
    a=p.parse_args(argv)
    if not (a.use_provisional and a.chunksize>0 and 0<a.correlation_threshold<=1 and a.min_pairs>=3):p.error('Invalid settings or missing --use-provisional')
    if int(pd.__version__.split('.')[0])<2:p.error('pandas >= 2 required')
    try:import pyarrow.parquet
    except ImportError:p.error('pyarrow required for checked Parquet/CSV publication')
    try:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD;rank=comm.Get_rank();size=comm.Get_size()
    except ImportError:
        require(not any(k in os.environ for k in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','PMIX_RANK')),'mpi4py required under MPI');comm=None;rank=0;size=1
    for k,v in vars(a).copy().items():
        if isinstance(v,Path):setattr(a,k,v.resolve())
    a.audit=a.events/'02a_audit';a.harmonized=a.input/'03b_harmonized_events';a.finalized=a.derived
    a.biomarkers=a.derived/'04a_biomarkers';a.scores=a.derived/'04b_scores';a.derived_audit=a.derived/'04c_audit'
    a.extract_script=a.script_02;a.harmonize_script=a.script_03;a.script_03b=a.script_03
    a.scripts={k:a.script_02 for k in ('02','02a')}|{k:a.script_03 for k in ('03b','03d')}|{k:a.script_04 for k in ('04a','04b','04c','04d')}
    a.script_05=a.script_06=Path(__file__).resolve()
    # Catch per-rank import failures before entering a collective sub-stage.
    err=None
    try:
        harm=load(a.script_03,'p6_integrated03');ref,audit=harm.load_stage02(a.script_02);score=load(a.script_04,'p6_integrated04')
    except Exception:err=traceback.format_exc()
    errors=comm.allgather(err) if comm else [err]
    require(not any(errors),'\n'.join(e for e in errors if e))
    setup=None
    if rank==0:
        work=None
        try:
            require(not a.output.exists(),'Output already exists; choose a fresh directory')
            require(not any(a.output.is_relative_to(x) for x in (a.input,a.events,a.cohorts,a.derived)),'Output inside upstream input')
            s4,digest=preflight(a,ref,score)
            a.output.parent.mkdir(parents=True,exist_ok=True)
            work=Path(tempfile.mkdtemp(prefix='.05_pipeline_',dir=a.output.parent));work.chmod(0o700)
            setup=(None,work,s4,digest)
        except Exception:setup=(traceback.format_exc(),work,None,None)
    if comm:setup=comm.bcast(setup,root=0)
    err,work,s4,digest=setup
    if err:raise RuntimeError(err)
    a.bmi_policy=s4['bmi_policy'];a.bmi_policy_description=s4['bmi_policy_description'];a.stage04_hash=digest;a.stage04_score_hashes=s4['landmark_scores_sha256'];a.stage04_stroke_hash=s4['stroke_type_landmark_audit_sha256']
    ag=work/'05_aggregation';va=work/'06_validation';fi=work/'07_final'
    err=None
    try:
        if rank==0:print('05: aggregating 16 landmark snapshots',flush=True)
        AGGREGATE.run(SimpleNamespace(**(vars(a)|{'output':ag})),ref,audit,harm,score,comm,rank,size)
    except Exception:err=traceback.format_exc()
    errors=comm.gather(err,root=0) if comm else [err];err=None
    if rank==0:
        try:
            require(not any(errors),'\n'.join(e for e in errors if e))
            print('06: independent dataset validation',flush=True)
            VALIDATE.run(SimpleNamespace(**(vars(a)|{'input':ag,'output':va})),ref,harm,AGGREGATE,score)
            print('07: exact publication in Parquet and CSV',flush=True)
            PUBLISH.run(SimpleNamespace(input=ag,validation=va,output=fi,script_05=a.script_05,script_06=a.script_06))
            # Detect any changes to upstream manifests or script files during the run.
            _,digest2=preflight(a,ref,score);require(digest2==digest,'Stage 04 summary changed during run')
            require(not a.output.exists(),'Output already exists')
            for path in fi.iterdir():
                require(not (work/path.name).exists(),f'Publication collision {path.name}');path.rename(work/path.name)
            fi.rmdir()
            paths={'05':ag/'05_manifest.json','06':va/'06_manifest.json','07':work/'07_manifest.json'}
            summary=dict(complete=True,stage='05',script_sha256=sha(Path(__file__)),stage04_run_summary_sha256=digest,stage04_script_sha256=s4['script_sha256'],bmi_policy=s4['bmi_policy'],bmi_policy_description=s4['bmi_policy_description'],bmi_reference_verification=s4.get('bmi_reference_verification'),manifests={k:{'path':str(v.relative_to(work)),'sha256':sha(v)} for k,v in paths.items()},expected_rows=s4['expected_rows'],landmarks_hours=HOURS,columns=428,predictors=422,metadata_columns=[PID,ID,H,STROKE],stroke_type_policy=STROKE_POLICY,stroke_type_landmark_audit_sha256=sha(work/'07_stroke_type_landmark_eligibility.csv'),mpi_ranks=size,provisional=True,notes=['Independent validation and final publication executed on rank 0.','BMI provenance/causal reference stay upstream, not predictors. Separate Height and Weight remain original landmark-based features.','No patient exclusion, imputation, model fitting or encoding.','stroke_type is metadata and excluded from feature_names.txt and predictor matrices.'])
            (work/'05_run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            require(not a.output.exists(),'Output already exists');work.rename(a.output)
            print('Completed integrated Stage 05:',a.output,flush=True)
        except Exception:
            err=traceback.format_exc()
            if work.exists():(work/'05_error.txt').write_text(err,encoding='utf-8');err+=f'\nDiagnostic files: {work}'
    if comm:err=comm.bcast(err,root=0)
    if err:raise RuntimeError(err)

if __name__=='__main__':main()
