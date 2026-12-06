#!/usr/bin/env python3
"""P6 Stage 06: categorical inventory, explicit harmonization, and one-hot encoding.
Retain all validated non-categorical values; publish only after all checks pass.
Run on the secure server, in a single process.
"""
import argparse
import os
import traceback
from types import SimpleNamespace
from pandas.testing import assert_frame_equal
import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
import pandas as pd
import numpy as np

KEY = ['p6_patient_id', 'p6_stay_id', 'landmark_hours']
IDS = KEY[:2]
TARGETS = ['LOS', 'Mortality']
DBS = {'mimic': 'MIMIC_Dataset', 'eicu': 'eICU_Dataset'}
STROKE = 'stroke_type'
META = KEY + [STROKE]
STROKE_TYPES = ('ischemic', 'hemorrhagic', 'mixed')
STROKE_POLICY = 'Fixed Stage 01 cohort metadata; not a predictor.'
INPUT_COLUMNS = 428
INPUT_PREDICTORS = 422
OUTPUT_COLUMNS = 434
OUTPUT_PREDICTORS = 428
HOURS = list(range(3, 49, 3))
RACE = ['WHITE', 'BLACK', 'ASIAN', 'HISPANIC_LATINO', 'NATIVE_AMERICAN', 'OTHER_UNKNOWN']
GENDER = ['M', 'F']
# Explicit vocabulary from original 05e_race_harmonization.py.
MIMIC_GROUPS = {
    'WHITE': ['WHITE', 'WHITE - BRAZILIAN', 'WHITE - EASTERN EUROPEAN', 'WHITE - OTHER EUROPEAN', 'WHITE - RUSSIAN'],
    'BLACK': ['BLACK/AFRICAN', 'BLACK/AFRICAN AMERICAN', 'BLACK/CAPE VERDEAN', 'BLACK/CARIBBEAN ISLAND', 'BLACK'],
    'ASIAN': ['ASIAN', 'ASIAN - ASIAN INDIAN', 'ASIAN - CHINESE', 'ASIAN - KOREAN', 'ASIAN - SOUTH EAST ASIAN'],
    'HISPANIC_LATINO': ['HISPANIC OR LATINO', 'HISPANIC/LATINO - CENTRAL AMERICAN', 'HISPANIC/LATINO - COLUMBIAN', 'HISPANIC/LATINO - CUBAN', 'HISPANIC/LATINO - DOMINICAN', 'HISPANIC/LATINO - GUATEMALAN', 'HISPANIC/LATINO - HONDURAN', 'HISPANIC/LATINO - MEXICAN', 'HISPANIC/LATINO - PUERTO RICAN', 'HISPANIC/LATINO - SALVADORAN'],
    'NATIVE_AMERICAN': ['AMERICAN INDIAN/ALASKA NATIVE'],
    'OTHER_UNKNOWN': ['MULTIPLE RACE/ETHNICITY', 'NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER', 'OTHER', 'PATIENT DECLINED TO ANSWER', 'PORTUGUESE', 'SOUTH AMERICAN', 'UNABLE TO OBTAIN', 'UNKNOWN', '']
}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')

@contextmanager
def publish(output):
    output = Path(output).resolve()
    require(not output.exists(), f'Output exists: {output}; choose a new directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.08_', dir=output.parent))
    try:
        yield stage
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise

def normalize(series):
    return series.astype('string').fillna('').str.strip().str.upper()

def proposals():
    race = {'variable':'race','categories':RACE,'normalization':'strip + uppercase; null -> empty string',
            'mimic_mapping':{v:k for k, vs in MIMIC_GROUPS.items() for v in vs},
            'eicu_mapping':dict(zip(['CAUCASIAN','AFRICAN AMERICAN','ASIAN','HISPANIC','NATIVE AMERICAN','OTHER/UNKNOWN',''], RACE+['OTHER_UNKNOWN'])),
            'unknown_category_policy':'raise_error','missing_value_policy':'OTHER_UNKNOWN',
            'one_hot_columns':['race_'+v for v in RACE]}
    gender = {'variable':'gender','categories':GENDER,'normalization':race['normalization'],
              'mimic_mapping':{'M':'M','F':'F','MALE':'M','FEMALE':'F','':None},
              'eicu_mapping':{'M':'M','F':'F','MALE':'M','FEMALE':'F','':None,'UNKNOWN':None},
              'unknown_category_policy':'raise_error','missing_value_policy':'preserve; all-zero at encoding',
              'one_hot_columns':['gender_'+v for v in GENDER]}
    return race, gender

def check_dictionary(d, variable):
    cats = RACE if variable == 'race' else GENDER
    require(d['variable']==variable and d['categories']==cats and d['one_hot_columns']==[variable+'_'+v for v in cats], 'Dictionary schema changed')
    for db in DBS:
        mp = d[db+'_mapping']
        require(isinstance(mp,dict) and all(k==k.strip().upper() for k in mp), 'Mapping keys must be normalized')
        require(all(v in cats or (variable=='gender' and v is None) for v in mp.values()), 'Invalid target category')
        require('' in mp and mp['']==('OTHER_UNKNOWN' if variable=='race' else None), 'Missing policy changed')

def subtype_report(df, db):
    require(df[STROKE].isin(STROKE_TYPES).all(), f'{db}: invalid stroke_type')
    require(not df.duplicated([IDS[1], KEY[2]]).any() and df[KEY[2]].isin(HOURS).all(), f'{db}: invalid subtype keys')
    require(df.groupby(IDS[1])[STROKE].nunique(dropna=False).eq(1).all(), f'{db}: stroke_type changed within stay')
    require(df.Mortality.isin([0,1]).all(), f'{db}: invalid mortality')
    rows = []
    for h in HOURS:
        g = df[df.landmark_hours.eq(h)]
        for kind in STROKE_TYPES:
            y = g[g[STROKE].eq(kind)]; n = len(y); d = int(y.Mortality.sum())
            rows.append(dict(database=db, landmark_hours=h, stroke_type=kind, eligible_patients=n, deaths=d, survivors=n-d, mortality_pct=100*d/n if n else np.nan, eligible_cohort_pct=100*n/len(g) if len(g) else np.nan))
    return pd.DataFrame(rows)


def compare_subtypes(actual, expected):
    keys = ['database', 'landmark_hours', STROKE]
    counts = ['eligible_patients', 'deaths', 'survivors']
    pct = ['mortality_pct', 'eligible_cohort_pct']
    for frame in (actual, expected):
        require(set(keys+counts+pct)<=set(frame.columns) and not frame.duplicated(keys).any(), 'Invalid subtype audit schema')
    x=actual.set_index(keys).sort_index(); y=expected.set_index(keys).sort_index()
    require(x.index.equals(y.index) and x[counts].eq(y[counts]).all().all() and np.allclose(x[pct],y[pct],rtol=0,atol=1e-10,equal_nan=True), 'Stroke subtype audit differs from Stage 07')


def read_subtype_reference(root, manifest):
    path=root/'07_stroke_type_landmark_eligibility.csv'
    require(sha(path)==manifest['stroke_type_landmark_audit_sha256']==manifest['reports'][path.name], 'Stage 07 subtype report hash mismatch')
    q=pd.read_csv(path)
    keys=['database','landmark_hours',STROKE]; counts=['eligible_patients','deaths','survivors']
    require(not q.duplicated(keys).any() and set(q[keys].itertuples(index=False,name=None))=={(db,h,k) for db in DBS for h in HOURS for k in STROKE_TYPES}, 'Stage 07 subtype report keys')
    n=q[counts].to_numpy(dtype=float)
    require(np.isfinite(n).all() and (n>=0).all() and (n==np.floor(n)).all() and q.eligible_patients.eq(q.deaths+q.survivors).all(), 'Invalid subtype reference counts')
    require(q.groupby('database').eligible_patients.sum().to_dict()==manifest['expected_rows'], 'Subtype reference row totals mismatch')
    return q


def validate_07(root, provisional):
    m = read_json(root/'07_manifest.json')
    require(m['stage']=='07' and m['complete'] is True and m['columns']==INPUT_COLUMNS and m['predictors']==INPUT_PREDICTORS and set(m['expected_rows'])==set(DBS) and m['metadata_columns']==META and m['stroke_type_policy']==STROKE_POLICY and m['sort_keys']==KEY and m['outcomes']==TARGETS, 'Invalid stage 07 manifest')
    require(not m['provisional'] or provisional, 'Use --use-provisional to acknowledge upstream limitations')
    for file, field in [('column_registry.csv','column_registry_sha256'),('feature_names.txt','feature_names_sha256'),('all_column_names.txt','all_column_names_sha256')]:
        require(sha(root/file)==m[field], f'Stage 07 hash mismatch: {file}')
    reg = pd.read_csv(root/'column_registry.csv',keep_default_na=False)
    cols = reg.column.tolist()
    require(len(cols)==INPUT_COLUMNS and len(set(cols))==INPUT_COLUMNS and cols[:len(META)]==META and cols[-2:]==TARGETS and cols==(root/'all_column_names.txt').read_text().splitlines(), 'Stage 07 column order mismatch')
    pred = reg.loc[reg.role.isin(['predictor','predictor_candidate_sofa']),'column'].tolist()
    require(pred==cols[len(META):-len(TARGETS)]==(root/'feature_names.txt').read_text().splitlines() and len(pred)==INPUT_PREDICTORS and {'Gender','Ethnicity'}.issubset(pred), 'Stage 07 predictors mismatch')
    require(reg.loc[reg.role.eq('metadata'),'column'].tolist()==META and reg.loc[reg.role.eq('outcome'),'column'].tolist()==TARGETS and reg.set_index('column').at[STROKE,'dtype']=='string', 'Stage 07 metadata/outcome roles mismatch')
    read_subtype_reference(root,m)
    return m,reg

def load_dataset(root, db, manifest, reg):
    path = root/(DBS[db]+'.parquet')
    require(sha(path)==manifest['databases'][db]['parquet_sha256'], f'{db}: stage 07 Parquet hash mismatch')
    df = pd.read_parquet(path,engine='pyarrow')
    require(df.columns.tolist()==reg.column.tolist() and len(df)==manifest['expected_rows'][db], f'{db}: shape/schema mismatch')
    require(all(str(df[r.column].dtype)==r.dtype for r in reg.itertuples()), f'{db}: dtype mismatch')
    require(not df[META+TARGETS].isna().any().any() and not df.duplicated(KEY).any() and pd.MultiIndex.from_frame(df[KEY]).is_monotonic_increasing, f'{db}: invalid keys/order')
    require(df[KEY[0]].nunique()==df.loc[df.landmark_hours.eq(3),KEY[0]].nunique() and df.groupby(KEY[0])[KEY[1]].nunique().eq(1).all() and df.groupby(KEY[1])[KEY[0]].nunique().eq(1).all(), f'{db}: patient/stay mismatch')
    require(set(df.landmark_hours)==set(HOURS) and df.Mortality.isin([0,1]).all() and df.groupby(KEY[0])[TARGETS].nunique().eq(1).all().all() and df.LOS.gt(df.landmark_hours/24).all(), f'{db}: invalid outcomes')
    for c in ['Gender','Ethnicity','Age','BMI_admission',STROKE]:
        require(df.groupby(KEY[0])[c].nunique(dropna=False).le(1).all(), f'{db}: inconsistent {c}')
    expected=read_subtype_reference(root,manifest)
    compare_subtypes(subtype_report(df,db),expected[expected.database.eq(db)])
    return df

def load_raw(root, events, db, df):
    path = root/db/'demographics_raw.parquet'
    require(sha(path)==sha(events/db/path.name), f'{db}: raw demographics differs from stage 02')
    race_col = 'race' if db=='mimic' else 'ethnicity'
    raw = pd.read_parquet(path,columns=IDS+[STROKE,'gender',race_col],engine='pyarrow').rename(columns={'gender':'raw_gender',race_col:'raw_race'})
    m2=read_json(events/'02_manifest.json')
    cohorts={r['database']:r for r in m2['cohorts']}
    require(m2['complete'] is True and len(cohorts)==len(m2['cohorts'])==len(DBS) and set(cohorts)==set(DBS),'Stage 02 cohort metadata mismatch')
    require(len(raw)==cohorts[db]['patients'] and not raw[IDS].isna().any().any() and not raw[IDS[0]].duplicated().any() and not raw[IDS[1]].duplicated().any(), f'{db}: invalid raw demographic keys')
    for c in IDS:
        raw[c]=raw[c].astype('string')
    require(raw[STROKE].isin(STROKE_TYPES).all(),f'{db}: invalid raw stroke_type')
    raw[STROKE]=raw[STROKE].astype('string')
    for kind in STROKE_TYPES:
        require(int(raw[STROKE].eq(kind).sum())==cohorts[db]['stroke_type_counts'][kind]['patients'],f'{db}: raw subtype count mismatch {kind}')
    keys=df[IDS+[STROKE]].drop_duplicates()
    check=keys.merge(raw,on=IDS,how='left',validate='one_to_one',indicator=True,suffixes=('_dataset','_raw'))
    require(check._merge.eq('both').all() and check[STROKE+'_dataset'].eq(check[STROKE+'_raw']).fillna(False).all(), f'{db}: demographic/stroke metadata join mismatch')
    return raw,sha(path)

def inventory(raw, df, db, dictionaries):
    counts=df.groupby(IDS,sort=False).size().rename('landmark_rows').reset_index()
    r=raw.merge(counts,on=IDS,how='left',validate='one_to_one')
    r['landmark_rows']=r.landmark_rows.fillna(0).astype(int)
    r['represented']=r.landmark_rows.gt(0).astype(int)
    results=[]
    for variable,d in zip(['race','gender'],dictionaries):
        c='raw_'+variable
        q=r.assign(raw_value=r[c].astype('string').fillna(''),normalized=normalize(r[c]),source_null=r[c].isna())
        for (original,normalized,is_null),g in q.groupby(['raw_value','normalized','source_null'],dropna=False):
            mp=d[db+'_mapping']; mapped=normalized in mp
            results.append(dict(database=db,variable=variable,raw_value=original,normalized=normalized,source_null=bool(is_null),cohort_patients=len(g),dataset_patients=int(g.represented.sum()),landmark_rows=int(g.landmark_rows.sum()),mapped=mapped,proposed_category=mp.get(normalized) if mapped else 'UNMAPPED'))
    return results

def run_analysis(a):
    m,reg=validate_07(a.input,a.use_provisional)
    d=proposals(); inv=[]; hashes={}
    with publish(a.output) as out:
        for db in DBS:
            df=load_dataset(a.input,db,m,reg); raw,h=load_raw(a.demographics,a.events,db,df)
            inv.extend(inventory(raw,df,db,d)); hashes[db]=h
        report=pd.DataFrame(inv); report.to_csv(out/'08a_categorical_inventory.csv',index=False)
        report.loc[~report.mapped].to_csv(out/'08a_unmapped_values.csv',index=False)
        for name,value in zip(['race','gender'],d): write_json(out/(name+'_dictionary_proposed.json'),value)
        write_json(out/'08a_manifest.json',dict(stage='08a',complete=True,script_sha256=sha(__file__),stage07_manifest_sha256=sha(a.input/'07_manifest.json'),raw_demographics_sha256=hashes,unmapped_categories=int((~report.mapped).sum()),provisional=m['provisional'],reports={f.name:sha(f) for f in out.iterdir()}))
    print(report.to_string(index=False)); print('Unmapped source categories:',int((~report.mapped).sum()))


def harmonize(df, raw, db, race, gender):
    # Reject unexpected values in the whole source cohort, even if not represented.
    raw=raw.copy()
    for variable,d in [('race',race),('gender',gender)]:
        values=normalize(raw['raw_'+variable]); mp=d[db+'_mapping']
        unknown=sorted(set(values)-set(mp))
        require(not unknown, f'{db} {variable}: unmapped values {unknown}; review dictionary before continuing')
        raw[variable]=values.map(mp).astype('string')
    linked=df[IDS].merge(raw[IDS+['race','gender']],on=IDS,how='left',sort=False,validate='many_to_one',indicator=True)
    require(linked._merge.eq('both').all(), 'Missing raw demographic match')
    assert_frame_equal(linked[IDS],df[IDS].reset_index(drop=True),check_dtype=True)
    result=df.copy()
    result['Gender']=linked.gender.array
    result['Ethnicity']=linked.race.array
    require(result.Ethnicity.notna().all(),'Missing harmonized race')
    unchanged=[c for c in df if c not in ['Gender','Ethnicity']]
    assert_frame_equal(df[unchanged],result[unchanged],check_exact=True,check_dtype=True)
    return result


def report_changes(old, new, db):
    counts=[]; transitions=[]
    for col in ['Gender','Ethnicity']:
        t=old[IDS+['landmark_hours']].copy()
        t['old']=old[col].fillna('MISSING'); t['new']=new[col].fillna('MISSING')
        for (before,after),g in t.groupby(['old','new']):
            transitions.append(dict(database=db,variable=col,old_category=before,new_category=after,patients=g[IDS[0]].nunique(),rows=len(g)))
        for h in [0]+HOURS:
            g=t if h==0 else t[t.landmark_hours.eq(h)]
            for version in ['old','new']:
                for cat,s in g.groupby(version):
                    counts.append(dict(database=db,variable=col,version=version,landmark_hours=h,category=cat,patients=s[IDS[0]].nunique(),rows=len(s)))
    return counts,transitions


def run_harmonization(a):
    m,reg=validate_07(a.input,a.use_provisional)
    ma=read_json(a.analysis/'08a_manifest.json')
    require(ma['complete'] is True and ma['stage']=='08a' and ma['stage07_manifest_sha256']==sha(a.input/'07_manifest.json') and ma['script_sha256']==sha(__file__),'08a lineage mismatch')
    for f,h in ma['reports'].items(): require(sha(a.analysis/f)==h,f'08a report changed: {f}')
    race=read_json(a.race_dictionary or a.analysis/'race_dictionary_proposed.json')
    gender=read_json(a.gender_dictionary or a.analysis/'gender_dictionary_proposed.json')
    check_dictionary(race,'race'); check_dictionary(gender,'gender')
    counts=[]; transitions=[]; files={}
    with publish(a.output) as out:
        for name,value in [('race',race),('gender',gender)]: write_json(out/(name+'_dictionary.json'),value)
        for db in DBS:
            df=load_dataset(a.input,db,m,reg); raw,h=load_raw(a.demographics,a.events,db,df)
            require(h==ma['raw_demographics_sha256'][db], 'Raw demographics changed since 08a')
            result=harmonize(df,raw,db,race,gender)
            c,t=report_changes(df,result,db); counts+=c; transitions+=t
            path=out/(DBS[db]+'.parquet')
            result.to_parquet(path,engine='pyarrow',index=False,compression='snappy')
            assert_frame_equal(result,pd.read_parquet(path,engine='pyarrow'),check_exact=True,check_dtype=True)
            files[db]=dict(parquet=path.name,parquet_sha256=sha(path),rows=len(result),patients=result[IDS[0]].nunique())
        pd.DataFrame(counts).to_csv(out/'08b_category_distribution.csv',index=False)
        pd.DataFrame(transitions).to_csv(out/'08b_category_transitions.csv',index=False)
        write_json(out/'08b_manifest.json',dict(stage='08b',complete=True,script_sha256=sha(__file__),stage08a_manifest_sha256=sha(a.analysis/'08a_manifest.json'),stage07_manifest_sha256=sha(a.input/'07_manifest.json'),raw_demographics_sha256=ma['raw_demographics_sha256'],provisional=m['provisional'],columns=INPUT_COLUMNS,predictors=INPUT_PREDICTORS,metadata_columns=META,stroke_type_policy=STROKE_POLICY,databases=files,dictionaries={n:sha(out/n) for n in ['race_dictionary.json','gender_dictionary.json']},reports={f:sha(out/f) for f in ['08b_category_distribution.csv','08b_category_transitions.csv']},notes=['Only Gender and Ethnicity replaced from original source fields.','Original race vocabulary merges Other/Unknown, including missing source race. Missing gender preserved.','No patient exclusion. Baseline availability assumption inherited.']))
    print(pd.DataFrame(transitions).to_string(index=False))


def encode(df, reg, race, gender):
    blocks=[]; registry=[]
    for r in reg.to_dict('records'):
        col=r['column']
        if col not in ['Gender','Ethnicity']:
            blocks.append(df[[col]]); registry.append(r); continue
        d=gender if col=='Gender' else race
        series=df[col]; cats=d['categories']
        require(set(series.dropna().unique())<=set(cats),f'{col}: invalid harmonized category')
        require(col=='Gender' or series.notna().all(), 'Missing harmonized ethnicity')
        dummy=pd.DataFrame({name:series.eq(cat).fillna(False).astype('uint8') for name,cat in zip(d['one_hot_columns'],cats)},index=df.index)
        require(dummy.sum(axis=1).eq(series.notna().astype('uint8')).all(), f'{col}: invalid one-hot encoding')
        blocks.append(dummy)
        for name in dummy:
            registry.append(dict(r,column=name,concept=col,unit='',aggregation='one_hot',source='08b_explicit_demographic_dictionary',dtype='uint8'))
    result=pd.concat(blocks,axis=1); newreg=pd.DataFrame(registry,columns=reg.columns)
    require(result.columns.tolist()==newreg.column.tolist() and result.columns.is_unique and result.shape==(len(df),OUTPUT_COLUMNS), 'Encoded schema mismatch')
    require(result.columns[:len(META)].tolist()==META and result.columns[-2:].tolist()==TARGETS,'Key/outcome placement changed')
    unchanged=[c for c in df if c not in ['Gender','Ethnicity']]
    assert_frame_equal(df[unchanged],result[unchanged],check_exact=True,check_dtype=True)
    return result,newreg


def export_checked(df,reg,path):
    pq=path.with_suffix('.parquet'); csv=path.with_suffix('.csv')
    df.to_parquet(pq,engine='pyarrow',compression='snappy',index=False)
    assert_frame_equal(df,pd.read_parquet(pq,engine='pyarrow'),check_exact=True,check_dtype=True)
    df.to_csv(csv,index=False,na_rep='',encoding='utf-8',lineterminator='\n')
    reread=pd.read_csv(csv,dtype=dict(zip(reg.column,reg.dtype)),keep_default_na=False,na_values=[''],float_precision='round_trip')
    assert_frame_equal(df,reread,check_exact=True,check_dtype=True)
    return dict(parquet=pq.name,parquet_sha256=sha(pq),csv=csv.name,csv_sha256=sha(csv),parquet_exact_roundtrip=True,csv_exact_roundtrip=True)


def run_encoding(a):
    m,reg=validate_07(a.input,a.use_provisional)
    mb=read_json(a.harmonized/'08b_manifest.json')
    require(mb['stage']=='08b' and mb['complete'] is True and mb['stage07_manifest_sha256']==sha(a.input/'07_manifest.json') and mb['columns']==INPUT_COLUMNS and mb['predictors']==INPUT_PREDICTORS and mb['metadata_columns']==META and mb['stroke_type_policy']==STROKE_POLICY,'08b lineage mismatch')
    require(mb['script_sha256']==sha(__file__),'08b script changed')
    for f,h in {**mb['dictionaries'],**mb['reports']}.items(): require(sha(a.harmonized/f)==h,f'08b hash mismatch: {f}')
    race=read_json(a.harmonized/'race_dictionary.json'); gender=read_json(a.harmonized/'gender_dictionary.json')
    check_dictionary(race,'race'); check_dictionary(gender,'gender')
    summaries=[]; landmarks=[]; coverage=[]; subtypes=[]; files={}; common=None
    expected_subtypes=read_subtype_reference(a.input,m)
    with publish(a.output) as out:
        for db in DBS:
            old=load_dataset(a.input,db,m,reg)
            path=a.harmonized/(DBS[db]+'.parquet')
            require(sha(path)==mb['databases'][db]['parquet_sha256'],'08b Parquet changed')
            df=pd.read_parquet(path,engine='pyarrow')
            require(df.columns.tolist()==old.columns.tolist() and len(df)==len(old),'08b shape mismatch')
            unchanged=[c for c in old if c not in ['Gender','Ethnicity']]
            assert_frame_equal(old[unchanged],df[unchanged],check_exact=True,check_dtype=True)
            for c in ['Gender','Ethnicity']: require(df.groupby(IDS[0])[c].nunique(dropna=False).le(1).all(),f'{db}: inconsistent {c}')
            result,newreg=encode(df,reg,race,gender)
            if common is None: common=newreg
            else: assert_frame_equal(common,newreg,check_exact=True,check_dtype=True)
            require(all(str(result[r.column].dtype)==r.dtype for r in newreg.itertuples()),'Encoded dtype mismatch')
            pred=newreg.loc[newreg.role.isin(['predictor','predictor_candidate_sofa']),'column'].tolist()
            require(len(pred)==OUTPUT_PREDICTORS and pred==result.columns[len(META):-len(TARGETS)].tolist() and STROKE not in pred and newreg.loc[newreg.role.eq('metadata'),'column'].tolist()==META,'Predictor role mismatch')
            subtype=subtype_report(result,db); compare_subtypes(subtype,expected_subtypes[expected_subtypes.database.eq(db)]); subtypes.append(subtype)
            files[db]=export_checked(result,newreg,out/DBS[db]); files[db]['source_sha256']=mb['databases'][db]['parquet_sha256']
            summaries.append(dict(database=db,rows=len(result),columns=len(result.columns),predictors=len(pred),patients=result[IDS[0]].nunique(),deaths=int(result.drop_duplicates(IDS[0]).Mortality.sum()),missing_predictor_cells=int(result[pred].isna().sum().sum()),unchanged_non_categorical_columns=len(unchanged),csv_exact_roundtrip=True,parquet_exact_roundtrip=True))
            for h in HOURS:
                g=result[result.landmark_hours.eq(h)]
                landmarks.append(dict(database=db,landmark_hours=h,rows=len(g),deaths=int(g.Mortality.sum()),missing_gender=int(g[gender['one_hot_columns']].sum(axis=1).eq(0).sum())))
                for col in gender['one_hot_columns']+race['one_hot_columns']:
                    coverage.append(dict(database=db,landmark_hours=h,feature=col,ones=int(g[col].sum()),zeros=int(g[col].eq(0).sum())))
        common.to_csv(out/'column_registry.csv',index=False)
        (out/'feature_names.txt').write_text('\n'.join(pred)+'\n')
        (out/'all_column_names.txt').write_text('\n'.join(common.column)+'\n')
        for f in mb['dictionaries']: shutil.copy2(a.harmonized/f,out/f)
        for f,data in [('08c_dataset_summary.csv',summaries),('08c_landmark_qc.csv',landmarks),('08c_one_hot_counts.csv',coverage)]: pd.DataFrame(data).to_csv(out/f,index=False)
        pd.concat(subtypes,ignore_index=True).to_csv(out/'08c_stroke_type_landmark_eligibility.csv',index=False)
        reports={f.name:sha(f) for f in out.iterdir() if f.suffix in ['.txt','.json','.csv'] and f.name not in [n+'.csv' for n in DBS.values()]}
        write_json(out/'08c_manifest.json',dict(stage='08c',complete=True,script_sha256=sha(__file__),stage07_manifest_sha256=sha(a.input/'07_manifest.json'),stage08b_manifest_sha256=sha(a.harmonized/'08b_manifest.json'),columns=OUTPUT_COLUMNS,predictors=OUTPUT_PREDICTORS,expected_rows=m['expected_rows'],metadata_columns=META,stroke_type_policy=STROKE_POLICY,stroke_type_landmark_audit_sha256=reports['08c_stroke_type_landmark_eligibility.csv'],stage07_stroke_type_landmark_audit_sha256=m['stroke_type_landmark_audit_sha256'],sort_keys=KEY,outcomes=TARGETS,provisional=m['provisional'],bmi_policy=m['bmi_policy'],stage04_run_summary_sha256=m['stage04_run_summary_sha256'],databases=files,column_registry_sha256=reports['column_registry.csv'],feature_names_sha256=reports['feature_names.txt'],all_column_names_sha256=reports['all_column_names.txt'],reports=reports,notes=['Original Gender and Ethnicity replaced by 8 uint8 indicators; all other columns unchanged.','Missing gender represented by two zeros; missing or explicitly unknown race mapped to OTHER_UNKNOWN.','No feature selection, imputation of clinical measurements, or training.','stroke_type is metadata and is not one-hot encoded or included in predictors.']))
    print(pd.DataFrame(summaries).to_string(index=False))



def preflight(a):
    """Check integrated Stage 05 lineage and all data consumed by Stage 06."""
    root=a.input
    m7,reg=validate_07(root,a.use_provisional)
    sp=root/'05_run_summary.json'; s=read_json(sp)
    require(s['complete'] is True and s['stage']=='05' and s['expected_rows']==m7['expected_rows']
            and s['landmarks_hours']==HOURS and s['columns']==INPUT_COLUMNS and s['predictors']==INPUT_PREDICTORS and s['metadata_columns']==META and s['stroke_type_policy']==STROKE_POLICY,
            'Integrated Stage 05 summary mismatch')
    digest=sha(a.script_05)
    require(s['script_sha256']==digest,'Stage 05 generating script hash mismatch; use --script-05')
    paths={'05':root/'05_aggregation/05_manifest.json','06':root/'06_validation/06_manifest.json','07':root/'07_manifest.json'}
    manifests={}; hashes={}
    for k,path in paths.items():
        hashes[k]=sha(path); m=read_json(path); manifests[k]=m
        require(s['manifests'][k]['path']==str(path.relative_to(root)) and s['manifests'][k]['sha256']==hashes[k],f'{k}: summary lineage mismatch')
        require(m['complete'] is True and m['stage']==k and m['script_sha256']==digest,f'{k}: manifest/script mismatch')
    m5,m6=manifests['05'],manifests['06']
    require(m6['stage05_manifest_sha256']==m7['stage05_manifest_sha256']==hashes['05'] and m7['stage06_manifest_sha256']==hashes['06'],'Stage 05/06/07 lineage mismatch')
    require(m5['expected_rows']==m6['expected_rows']==m7['expected_rows']==s['expected_rows'] and m5['landmarks_hours']==HOURS,'Landmark design mismatch')
    require(m5['columns']==m6['columns']==INPUT_COLUMNS and m5['predictor_columns']==m6['predictors']==INPUT_PREDICTORS and m5['metadata_columns']==m6['metadata_columns']==META,'Upstream dimensions mismatch')
    require(m5['bmi_policy']==m6['bmi_policy']==m7['bmi_policy']==s['bmi_policy']=='G_late_store_early_observation','Unexpected BMI policy')
    require(m5['stage04_run_summary_sha256']==m6['stage04_run_summary_sha256']==m7['stage04_run_summary_sha256']==s['stage04_run_summary_sha256'],'Stage 04 lineage mismatch')
    require(sha(a.events/'02_manifest.json')==m5['upstream_manifest_sha256']['02'],'Stage 02 lineage mismatch')
    require(sha(a.demographics/'03d_manifest.json')==m5['upstream_manifest_sha256']['03d'],'Stage 03d lineage mismatch')
    require(sha(root/'05_aggregation/05_column_registry.csv')==sha(root/'06_validation/06_column_registry.csv')==m5['column_registry_sha256']==m6['column_registry_sha256'],'Intermediate registry mismatch')
    require(sha(root/'06_validation/06_bmi_validation.csv')==m6['bmi_validation_sha256'],'BMI validation report changed')
    require(m5['stroke_type_policy']==m6['stroke_type_policy']==m7['stroke_type_policy']==s['stroke_type_policy']==STROKE_POLICY,'Stroke policy mismatch')
    require(sha(root/'05_aggregation/05_stroke_type_landmark_eligibility.csv')==m5['stroke_type_landmark_audit_sha256'] and sha(root/'06_validation/06_stroke_type_landmark_eligibility.csv')==m6['stroke_type_landmark_audit_sha256'] and m7['stroke_type_landmark_audit_sha256']==s['stroke_type_landmark_audit_sha256'],'Stroke audit lineage mismatch')
    reference=read_subtype_reference(root,m7)
    compare_subtypes(pd.read_csv(root/'05_aggregation/05_stroke_type_landmark_eligibility.csv'),reference)
    compare_subtypes(pd.read_csv(root/'06_validation/06_stroke_type_landmark_eligibility.csv'),reference)
    for name,d in m7['reports'].items():require(sha(root/name)==d,f'Stage 07 report changed: {name}')
    files={}
    for db in DBS:
        f=m7['databases'][db]
        require(f['source_sha256']==m5['database_file_sha256'][db]['output']==m6['databases'][db]['stage05_dataset_sha256'],f'{db}: source lineage mismatch')
        require(f['parquet']==DBS[db]+'.parquet' and f['csv']==DBS[db]+'.csv',f'{db}: unexpected file names')
        require(sha(root/f['parquet'])==f['parquet_sha256'] and sha(root/f['csv'])==f['csv_sha256'],f'{db}: Stage 07 file hash mismatch')
        raw=sha(a.demographics/db/'demographics_raw.parquet')
        require(raw==sha(a.events/db/'demographics_raw.parquet'),f'{db}: raw demographics mismatch')
        files[db]=raw
    dictionaries={}
    for var in ('race','gender'):
        path=getattr(a,var+'_dictionary')
        if path is not None:
            check_dictionary(read_json(path),var);dictionaries[var]=sha(path)
    return s,dict(stage05_summary=sha(sp),manifests=hashes,raw_demographics=files,dictionaries=dictionaries,stage02_manifest=sha(a.events/'02_manifest.json'),stage03d_manifest=sha(a.demographics/'03d_manifest.json'))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('input','demographics','events','output'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--script-05',type=Path,default=Path(__file__).with_name('05_build_p6_datasets.py'))
    p.add_argument('--race-dictionary',type=Path,help='Reviewed complete race mapping, if needed')
    p.add_argument('--gender-dictionary',type=Path,help='Reviewed complete gender mapping, if needed')
    p.add_argument('--use-provisional',action='store_true')
    a=p.parse_args(argv)
    require(not any(int(os.environ.get(k,'1'))>1 for k in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','PMIX_SIZE')),'Run Stage 06 in one process, not MPI')
    import pyarrow
    for k,v in vars(a).copy().items():
        if isinstance(v,Path):setattr(a,k,v.resolve())
    require(not a.output.exists(),'Output already exists; choose a fresh directory')
    require(not any(a.output.is_relative_to(x) for x in (a.input,a.demographics,a.events)),'Output inside upstream input')
    s,frozen=preflight(a)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='.06_pipeline_',dir=a.output.parent));work.chmod(0o700)
    analysis=work/'08a_analysis';harmonized=work/'08b_harmonization';final=work/'08c_final'
    try:
        print('08a: source-native categorical inventory',flush=True)
        run_analysis(SimpleNamespace(**(vars(a)|{'output':analysis})))
        # Preserve the inventory if an unknown category needs manual review.
        print('08b: explicit categorical harmonization',flush=True)
        run_harmonization(SimpleNamespace(**(vars(a)|{'analysis':analysis,'output':harmonized})))
        print('08c: fixed-schema one-hot encoding and exact publication',flush=True)
        run_encoding(SimpleNamespace(**(vars(a)|{'harmonized':harmonized,'output':final})))
        _,current=preflight(a);require(current==frozen,'Upstream reference changed during run')
        require(not a.output.exists(),'Output already exists')
        for path in final.iterdir():
            require(not (work/path.name).exists(),f'Publication collision {path.name}');path.rename(work/path.name)
        final.rmdir()
        manifests={'08a':analysis/'08a_manifest.json','08b':harmonized/'08b_manifest.json','08c':work/'08c_manifest.json'}
        summary=dict(complete=True,stage='06',script_sha256=sha(__file__),stage05_run_summary_sha256=frozen['stage05_summary'],stage05_script_sha256=s['script_sha256'],stage07_manifest_sha256=frozen['manifests']['07'],stage04_run_summary_sha256=s['stage04_run_summary_sha256'],bmi_policy=s['bmi_policy'],bmi_policy_description=s['bmi_policy_description'],bmi_reference_verification=s.get('bmi_reference_verification'),manifests={k:{'path':str(v.relative_to(work)),'sha256':sha(v)} for k,v in manifests.items()},expected_rows=s['expected_rows'],landmarks_hours=HOURS,columns=OUTPUT_COLUMNS,predictors=OUTPUT_PREDICTORS,metadata_columns=META,stroke_type_policy=STROKE_POLICY,stroke_type_landmark_audit_sha256=sha(work/'08c_stroke_type_landmark_eligibility.csv'),stage07_stroke_type_landmark_audit_sha256=s['stroke_type_landmark_audit_sha256'],provisional=s['provisional'],notes=['Explicit demographic dictionaries; default eICU gender UNKNOWN maps to missing (two zero indicators); other unmapped categories require review.','Only Gender and Ethnicity replaced by 8 uint8 indicators; all non-categorical columns checked exactly.','BMI policy and retrospective limitation inherited; no model fitting, feature selection or splitting.','stroke_type remains fixed metadata; not encoded and excluded from feature_names.txt.'])
        write_json(work/'06_run_summary.json',summary)
        require(not a.output.exists(),'Output already exists');work.rename(a.output)
        print('Completed integrated Stage 06:',a.output,flush=True)
    except BaseException:
        if work.exists():
            (work/'06_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            print('Diagnostic files:',work,flush=True)
        raise

if __name__=='__main__':main()
