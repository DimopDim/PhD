#!/usr/bin/env python3
"""P6 stage 02: extract and audit source-native records for the primary index ICU cohort.

This is a restricted raw-data layer, NOT a model input dataset. All source
columns are retained for event tables. Timing metadata distinguishes observation
and availability; delayed/unknown records and interval totals need later review.
Only pre-ICU height in the same hospital admission is an observation exception.
The default run also audits written partitions and landmark candidate coverage.
The final output is published only after both phases succeed.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import traceback
from collections import Counter, defaultdict
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/home/ddimopoulos/Datasets/00_Datasets')
# (directory, observation/start clock, recorded clock, interval end clock)
MIMIC = {
    'chartevents': ('icu', 'charttime', 'storetime', None),
    'labevents': ('hosp', 'charttime', 'storetime', None),
    'inputevents': ('icu', 'starttime', 'storetime', 'endtime'),
    'outputevents': ('icu', 'charttime', 'storetime', None),
    'procedureevents': ('icu', 'starttime', 'storetime', 'endtime'),
}
EICU = {
    'lab': ('', 'labresultoffset', 'labresultrevisedoffset', None),
    'customlab': ('', 'labotheroffset', None, None),
    'nursecharting': ('', 'nursingchartoffset', 'nursingchartentryoffset', None),
    'vitalperiodic': ('', 'observationoffset', None, None),
    'vitalaperiodic': ('', 'observationoffset', None, None),
    'infusiondrug': ('', 'infusionoffset', None, None),
    'intakeoutput': ('', 'intakeoutputoffset', 'intakeoutputentryoffset', None),
    'respiratorycharting': ('', 'respchartoffset', 'respchartentryoffset', None),
    'respiratorycare': ('', 'respcarestatusoffset', None, 'ventendoffset'),
}
HEIGHT_IDS = {'226707', '226730'}
STROKE_TYPES = ('ischemic', 'hemorrhagic', 'mixed')
# Only these clocks are used as explicit availability proxies. Others remain unknown.
PROXY = {'vitalperiodic', 'vitalaperiodic'}
# Records from these sources may contain future end times, amounts or totals.
REVIEW = {'inputevents', 'procedureevents', 'infusiondrug', 'intakeoutput', 'respiratorycare', 'respiratorycharting'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def locate(root, name):
    for ext in ('.csv.gz', '.csv', '.parquet'):
        matches = [p for p in root.iterdir() if p.is_file() and p.name.lower() == name.lower() + ext]
        if len(matches) > 1:
            raise ValueError(f'Ambiguous source: {matches}')
        if matches:
            return matches[0]
    raise FileNotFoundError(f'{name} under {root}')


def header(path):
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        names = pq.ParquetFile(path).schema_arrow.names
    else:
        names = list(pd.read_csv(path, nrows=0).columns)
    mapping = {str(c).lower(): c for c in names}
    if len(mapping) != len(names):
        raise ValueError(f'Case-insensitive column collision: {path}')
    return mapping


def batches(path, size, names=None):
    mapping = header(path)
    names = list(mapping) if names is None else list(dict.fromkeys(names))
    if set(names) - set(mapping):
        raise ValueError(f'{path}: missing columns {sorted(set(names)-set(mapping))}')
    original = [mapping[c] for c in names]
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        source = (b.to_pandas().astype('string') for b in pq.ParquetFile(path).iter_batches(batch_size=size, columns=original))
    else:
        source = pd.read_csv(path, usecols=original, chunksize=size, dtype='string', keep_default_na=False, na_values=[''])
    for frame in source:
        frame.columns = frame.columns.str.lower()
        yield frame[names]


def small(path, size, names=None):
    frames = list(batches(path, size, names))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=names or list(header(path)))


def num(x):
    y = pd.to_numeric(x, errors='coerce').astype(float)
    return y.where(np.isfinite(y))


def dates(x):
    return pd.to_datetime(x, errors='coerce', format='mixed')


def minutes(x, admit):
    return (dates(x) - admit).dt.total_seconds() / 60


def verify_keys(frame, keys, label):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f'{label}: missing or duplicate key {keys}')


class Sink:
    """Stream one file per source; stable raw string schema across chunks."""
    def __init__(self, path, fmt):
        self.path, self.fmt = path, fmt
        self.writer = None
        self.started = False

    def write(self, frame):
        if self.fmt == 'parquet':
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if self.writer is None:
                self.writer = pq.ParquetWriter(self.path, table.schema, compression='zstd')
            self.writer.write_table(table.cast(self.writer.schema))
        else:
            frame.to_csv(self.path, mode='a' if self.started else 'w', header=not self.started,
                         index=False, compression='gzip')
        self.started = True

    def close(self):
        if self.writer is not None:
            self.writer.close()


def save(frame, base, fmt):
    path = base.with_suffix('.parquet' if fmt == 'parquet' else '.csv.gz')
    sink = Sink(path, fmt)
    try:
        sink.write(frame)
    finally:
        sink.close()
    return path


def selected(path, lookup, keys, size, fields):
    """Read small demographic tables once; keep only selected patients/admissions."""
    names = keys + [v for v in fields if v in header(path) and v not in keys]
    ids = set(lookup[keys[0]])
    parts = []
    for b in batches(path, size, names):
        parts.append(b.loc[b[keys[0]].isin(ids)].merge(lookup[keys].drop_duplicates(), on=keys, validate='many_to_one'))
    result = pd.concat(parts, ignore_index=True)
    verify_keys(result, keys, str(path))
    return result


def stroke_type_summary(c, mortality):
    """Disjoint counts for the selected Stage 01 cohort; never reclassify ICDs."""
    if not c.stroke_type.isin(STROKE_TYPES).all():
        raise ValueError('Missing or invalid stroke_type')
    result = {}
    for kind in STROKE_TYPES:
        mask = c.stroke_type.eq(kind)
        n = int(mask.sum())
        deaths = int(mortality.loc[mask].sum())
        result[kind] = dict(patients=n, deaths=deaths, survivors=n-deaths,
                            mortality_pct=100*deaths/n if n else None)
    if sum(x['patients'] for x in result.values()) != len(c):
        raise ValueError('Stroke type count reconciliation failed')
    return result


def subtype_landmark_report(db, c, landmarks):
    """Fixed type from Stage 01; strict alive/in-ICU eligibility at each landmark."""
    rows = []
    mortality = num(c.in_hospital_mortality)
    for h in [0] + list(landmarks):
        eligible = c._eligible_end.gt(h*60)
        hrows = []
        for kind in STROKE_TYPES:
            mask = eligible & c.stroke_type.eq(kind)
            patients = int(mask.sum())
            deaths = int(mortality.loc[mask].sum())
            hrows.append(dict(database=db, landmark_hours=h, stroke_type=kind,
                              eligible_patients=patients, deaths=deaths,
                              survivors=patients-deaths,
                              mortality_pct=100*deaths/patients if patients else None,
                              eligible_cohort_pct=100*patients/int(eligible.sum()) if eligible.any() else None))
        if sum(r['eligible_patients'] for r in hrows) != int(eligible.sum()) or sum(r['deaths'] for r in hrows) != int(mortality.loc[eligible].sum()):
            raise ValueError(f'{db}/{h}: subtype landmark reconciliation failed')
        rows.extend(hrows)
    return rows


def prepare(db, root, source, manifest, out, args):
    """Validate index cohorts; export outcomes independently of demographics."""
    mimic = db == 'mimic'
    pid, sid = ('subject_id', 'stay_id') if mimic else ('uniquepid', 'patientunitstayid')
    keys = [pid, sid] + (['hadm_id'] if mimic else [])
    fields = keys + ['in_hospital_mortality', 'stroke_type'] + (['intime', 'outtime'] if mimic else ['unitdischargeoffset'])
    c = small(locate(source, db + '_stroke_first_icu_stay'), args.chunksize, fields)
    verify_keys(c, [pid], db); verify_keys(c, [sid], db)
    if c[keys].isna().any().any():
        raise ValueError(f'{db}: missing cohort identifiers')
    mortality = num(c.in_hospital_mortality)
    expected = manifest['databases'][db]
    if c.empty or len(c) != expected['included_patients'] or not mortality.isin([0, 1]).all() or int(mortality.sum()) != expected['in_hospital_deaths']:
        raise ValueError(f'{db}: cohort mismatch with stage 01 manifest')
    types = stroke_type_summary(c, mortality)
    if types != expected.get('stroke_type_counts'):
        raise ValueError(f'{db}: stroke_type counts differ from Stage 01 manifest')
    if manifest.get('diagnosis_mode') == 'primary' and types != expected.get('stroke_type_counts_primary'):
        raise ValueError(f'{db}: selected stroke types differ from primary phenotype')
    c['p6_patient_id'] = c[pid].astype('string')
    c['p6_stay_id'] = c[sid].astype('string')
    d = out / db
    d.mkdir()
    if mimic:
        c['_admit'] = dates(c.intime)
        c['_end'] = minutes(c.outtime, c._admit)
        admkeys = ['subject_id', 'hadm_id']
        verify_keys(c, admkeys, db)
        admissions = selected(locate(root/'hosp', 'admissions'), c, admkeys, args.chunksize,
                              ['admittime', 'dischtime', 'deathtime', 'race', 'marital_status', 'language', 'insurance'])
        patients = selected(locate(root/'hosp', 'patients'), c, [pid], args.chunksize,
                            ['anchor_age', 'anchor_year', 'gender'])
        if len(admissions) != len(c) or len(patients) != len(c):
            raise ValueError('MIMIC demographic join is incomplete')
        c = c.merge(admissions, on=admkeys, validate='one_to_one').merge(patients, on=pid, validate='one_to_one')
        if 'admittime' not in c:
            raise ValueError('admittime required for pre-ICU admission height')
        c['_hospital_start'] = minutes(c.admittime, c._admit)
        # Preserve the previous P6 anonymised-age convention. Raw anchors remain.
        age = (num(c.anchor_age) + c._admit.dt.year - num(c.anchor_year)).clip(upper=91)
        demo = ['gender', 'race', 'marital_status', 'language', 'insurance', 'anchor_age', 'anchor_year']
        bounds = {f: minutes(c[f], c._admit) for f in ('dischtime', 'deathtime') if f in c}
    else:
        c['_end'] = num(c.unitdischargeoffset)
        patient = selected(locate(root, 'patient'), c, [sid], args.chunksize,
                           ['uniquepid', 'age', 'gender', 'ethnicity', 'admissionheight', 'admissionweight', 'hospitaldischargeoffset'])
        if len(patient) != len(c):
            raise ValueError('eICU patient join is incomplete')
        patient = patient.rename(columns={'uniquepid': '_source_pid'})
        c = c.merge(patient, on=sid, validate='one_to_one')
        if '_source_pid' not in c or not c[pid].eq(c._source_pid).fillna(False).all():
            raise ValueError('eICU patient identifiers disagree')
        age = num(c.age.str.strip().str.replace(r'^>\s*89$', '90', regex=True))
        demo = ['gender', 'ethnicity', 'admissionheight', 'admissionweight', 'age']
        bounds = {'hospitaldischargeoffset': num(c.hospitaldischargeoffset)} if 'hospitaldischargeoffset' in c else {}
    if not c._end.gt(0).all():
        raise ValueError(f'{db}: invalid ICU duration')
    c['_cutoff'] = c._end.clip(upper=args.horizon_hours * 60)
    bad = pd.Series(False, index=c.index)
    # Do not silently drop index stays. Earlier known hospital/death boundaries
    # restrict records only; actual ICU LOS and outcome are not altered.
    for field, offset in bounds.items():
        bad |= (c[field].notna() & offset.isna()) | offset.lt(0)
        c['_cutoff'] = c._cutoff.where(~offset.lt(c._cutoff), offset)
    c['_cutoff'] = c._cutoff.where(~bad)
    c['_invalid_interval'] = bad
    outcomes = c[['p6_patient_id', 'p6_stay_id']].copy()
    outcomes['LOS'] = c._end / 1440
    outcomes['Mortality'] = num(c.in_hospital_mortality).astype('int8')
    save(outcomes, d/'outcomes', args.format)
    # The subtype is cohort metadata, not a demographic measurement or predictor.
    # Do not duplicate it in the source-native event tables or outcomes.
    dem = c[['p6_patient_id', 'p6_stay_id'] + [v for v in demo if v in c] + ['stroke_type']].copy()
    dem['age_years'] = age.where(age.ge(0))
    # Admission/static fields have no separate recording timestamps; review before modeling.
    save(dem, d/'demographics_raw', args.format)
    for group, name in [('icu', 'd_items'), ('hosp', 'd_labitems')] if mimic else []:
        dictionary = small(locate(root/group, name), args.chunksize)
        verify_keys(dictionary, ['itemid'], name)
        save(dictionary, d/name, args.format)
    return c, {'database': db, 'patients': len(c), 'deaths': int(outcomes.Mortality.sum()),
               'invalid_observation_intervals': int(bad.sum()), 'age_missing': int(dem.age_years.isna().sum()),
               'stroke_type_counts': types,
               'admission_height_positive_patients': int(num(dem.admissionheight).gt(0).sum()) if 'admissionheight' in dem else None,
               'shorter_hospital_or_death_boundary': int((c._cutoff.lt(c._end.clip(upper=args.horizon_hours*60)) & ~bad).sum())}


def annotate(rows, clock, recorded, endclock, mimic, table, pre=False):
    """Preserve source time; add conservative availability annotations."""
    obs = minutes(rows[clock], rows._admit) if mimic else num(rows[clock])
    rec = (minutes(rows[recorded], rows._admit) if mimic else num(rows[recorded])) if recorded and recorded in rows else pd.Series(np.nan, index=rows.index)
    keep = obs.ge(0) & obs.le(rows._cutoff)
    if pre:
        keep = obs.lt(0) & obs.ge(rows._hospital_start) & rows._cutoff.notna()
    rows = rows.loc[keep].copy()
    obs, rec = obs.loc[rows.index], rec.loc[rows.index]
    basis = pd.Series('unknown', index=rows.index, dtype='string')
    basis.loc[rec.notna()] = 'recorded_clock'
    avail = pd.concat([obs, rec], axis=1).max(axis=1).where(rec.notna())
    if table in PROXY and not recorded:
        avail = obs.copy(); basis[:] = 'observation_proxy'
    # Raw pre-ICU height is valid only after the actual recorded clock.
    state = pd.Series('unknown', index=rows.index, dtype='string')
    state.loc[avail.notna() & avail.le(rows._cutoff)] = 'by_cutoff'
    state.loc[avail.gt(rows._cutoff)] = 'after_cutoff'
    rows['p6_event_offset_minutes'] = obs.astype(float)
    rows['p6_recorded_offset_minutes'] = rec.astype(float)
    rows['p6_available_offset_minutes'] = avail.astype(float)
    rows['p6_availability_basis'] = basis
    rows['p6_availability_status'] = state
    rows['p6_pre_icu_height'] = bool(pre)
    rows['p6_requires_field_review'] = table in REVIEW
    interval_end = (minutes(rows[endclock], rows._admit) if mimic else num(rows[endclock])) if endclock and endclock in rows else pd.Series(np.nan, index=rows.index)
    rows['p6_interval_end_offset_minutes'] = interval_end.astype(float)
    # A true flag is not a license to use every raw field: free text, doses,
    # future durations, and discharge-related labels need field-level filtering.
    return rows


META = ['p6_patient_id','p6_stay_id','p6_event_offset_minutes','p6_recorded_offset_minutes',
        'p6_available_offset_minutes','p6_availability_basis','p6_availability_status',
        'p6_pre_icu_height','p6_requires_field_review','p6_interval_end_offset_minutes']


def extract(db, table, root, c, out, args):
    mimic = db == 'mimic'
    group, clock, recorded, endclock = (MIMIC if mimic else EICU)[table]
    path = locate(root/group, table)
    names = list(header(path))
    if any(n.startswith('p6_') or n.startswith('_') for n in names):
        raise ValueError(f'{path}: reserved name collision')
    keys = (['subject_id', 'hadm_id'] + (['stay_id'] if group == 'icu' else [])) if mimic else ['patientunitstayid']
    if set(keys + [clock]) - set(names):
        raise ValueError(f'{path}: missing join or observation clock')
    meta = ['p6_patient_id', 'p6_stay_id', '_cutoff'] + (['_admit', '_hospital_start'] if mimic else [])
    lookup = c[keys + meta]
    verify_keys(lookup, keys, table)
    ids = set(lookup[keys[0]])
    pre_lookup = c[['subject_id','hadm_id'] + meta] if mimic and table == 'chartevents' else None
    if pre_lookup is not None and 'itemid' not in names:
        raise ValueError('chartevents itemid is required for admission height')
    suffix = '.parquet' if args.format == 'parquet' else '.csv.gz'
    sink = Sink(out/db/(table+suffix), args.format)
    late_sink = Sink(out/db/(table+'_not_ready'+suffix), args.format)
    stats = Counter(scanned_rows=0, linked_rows=0, in_horizon_rows=0, pre_icu_height_rows=0,
                    exported_ready_rows=0, exported_not_ready_rows=0, after_cutoff_rows=0,
                    unknown_availability_rows=0, observation_proxy_rows=0, interval_end_after_cutoff_rows=0)
    stays, ready_stays, height_stays = set(), set(), set()
    height_valid, height_at_zero, height_pre_valid = set(), set(), set()
    def emit(rows):
        if rows.empty:
            return
        stats['interval_end_after_cutoff_rows'] += int(rows.p6_interval_end_offset_minutes.gt(rows._cutoff).sum())
        stats['after_cutoff_rows'] += int(rows.p6_availability_status.eq('after_cutoff').sum())
        stats['unknown_availability_rows'] += int(rows.p6_availability_status.eq('unknown').sum())
        stats['observation_proxy_rows'] += int(rows.p6_availability_basis.eq('observation_proxy').sum())
        stays.update(rows.p6_stay_id)
        ok = rows.p6_availability_status.eq('by_cutoff')
        ready_stays.update(rows.loc[ok, 'p6_stay_id'])
        height_stays.update(rows.loc[ok & rows.p6_pre_icu_height, 'p6_stay_id'])
        if mimic and table == 'chartevents':
            # Descriptive QC only; use explicit source units, not inferred units.
            if 'valueuom' in rows and ('valuenum' in rows or 'value' in rows):
                values = num(rows['valuenum'] if 'valuenum' in rows else rows['value'])
                unit = rows.valueuom.str.strip().str.lower()
                cm = values.where(rows.itemid.eq('226730') & unit.eq('cm'))
                cm = cm.fillna((values * 2.54).where(rows.itemid.eq('226707') & unit.isin(['in', 'inch', 'inches'])))
                valid = ok & cm.between(100, 250)
                height_valid.update(rows.loc[valid, 'p6_stay_id'])
                height_at_zero.update(rows.loc[valid & rows.p6_available_offset_minutes.le(0), 'p6_stay_id'])
                height_pre_valid.update(rows.loc[valid & rows.p6_pre_icu_height, 'p6_stay_id'])
        for mask, target, key in [(ok, sink, 'exported_ready_rows'), (~ok, late_sink, 'exported_not_ready_rows')]:
            if mask.any():
                target.write(rows.loc[mask, names + META]); stats[key] += int(mask.sum())
    try:
        for b in batches(path, args.chunksize):
            stats['scanned_rows'] += len(b)
            b = b.loc[b[keys[0]].isin(ids)]
            rows = b.merge(lookup, on=keys, validate='many_to_one')
            stats['linked_rows'] += len(rows)
            rows = annotate(rows, clock, recorded, endclock, mimic, table)
            stats['in_horizon_rows'] += len(rows)
            emit(rows)
            if pre_lookup is not None:
                # Match the same hospital admission even if a pre-ICU chart row
                # lacks a stay ID. Negative offsets avoid duplication with main extraction.
                h = b.loc[b.itemid.isin(HEIGHT_IDS)].merge(pre_lookup, on=['subject_id','hadm_id'], validate='many_to_one')
                h = annotate(h, clock, recorded, endclock, mimic, table, pre=True)
                stats['pre_icu_height_rows'] += len(h)
                emit(h)
        # Write typed empty outputs so downstream readers can rely on file existence.
        empty = pd.DataFrame({n: pd.Series(dtype='string') for n in names+META})
        for n in META:
            if n.endswith('_minutes'): empty[n] = pd.Series(dtype='float64')
        for n in ('p6_pre_icu_height','p6_requires_field_review'): empty[n] = pd.Series(dtype='bool')
        for target in (sink, late_sink):
            if not target.started: target.write(empty)
    finally:
        sink.close(); late_sink.close()
    if stats['in_horizon_rows'] + stats['pre_icu_height_rows'] != stats['exported_ready_rows'] + stats['exported_not_ready_rows']:
        raise AssertionError('Row reconciliation failed')
    return dict(database=db, source_table=table, path=str(path), status='ok', **stats,
                patients_with_records=len(stays), patients_with_ready_records=len(ready_stays),
                patients_with_ready_pre_icu_height=len(height_stays),
                patients_with_valid_height_by_cutoff=len(height_valid) if mimic and table == 'chartevents' else None,
                patients_with_valid_height_at_icu_admission=len(height_at_zero) if mimic and table == 'chartevents' else None,
                patients_with_valid_pre_icu_height_by_cutoff=len(height_pre_valid) if mimic and table == 'chartevents' else None,
                recorded_field=recorded if recorded in names else None,
                source_bytes=path.stat().st_size, raw_columns=len(names))



# ===== Integrated post-extraction QC (formerly Stage 02a) =====

ID = 'p6_stay_id'
PID = 'p6_patient_id'
OBS = 'p6_event_offset_minutes'
AV = 'p6_available_offset_minutes'
STATUS = 'p6_availability_status'
END = 'p6_interval_end_offset_minutes'
PRE = 'p6_pre_icu_height'
BASE = ['database','source_table','itemid_or_type','label','label_context','value_field','unit']
# Field allowlist for descriptive inventory, NOT a clinical feature allowlist.
M_FIELDS = {'chartevents':[('valuenum','valueuom'),('value','valueuom')],
 'labevents':[('valuenum','valueuom'),('value','valueuom')],
 'inputevents':[('amount','amountuom'),('rate','rateuom')],
 'outputevents':[('value','valueuom')], 'procedureevents':[('value','valueuom')]}
E_FIELDS = {
 'lab':(['labname','labtypeid'],[('labresult','labmeasurenamesystem'),('labresulttext','labmeasurenamesystem')]),
 'customlab':(['labothername','labothertypeid'],[('labotherresult',None)]),
 'nursecharting':(['nursingchartcelltypevalname','nursingchartcelltypevallabel','nursingchartcelltypecat'],[('nursingchartvalue',None)]),
 'infusiondrug':(['drugname'],[(v,None) for v in ['drugrate','infusionrate','drugamount','volumeoffluid','patientweight']]),
 'intakeoutput':(['celllabel','cellpath'],[(v,None) for v in ['cellvaluenumeric','cellvaluetext','intaketotal','outputtotal','dialysistotal','nettotal']]),
 'respiratorycharting':(['respchartvaluelabel','respcharttypecat'],[('respchartvalue',None)]),
 'respiratorycare':([],[(v,None) for v in ['airwaytype','ventstartoffset','ventendoffset']])}
VITAL = {'vitalperiodic','vitalaperiodic'}
# Deliberately narrow candidate map from observed stage-01b labels/item IDs.
# An item ID is source-specific. Units, specimens, clinical validity and timing
# of pairs are not certified by these matches.
M_CODES = {
 'chartevents':{'220546':'WBC','227457':'Platelets','227456':'Albumin','225641':'Lymph_pct','225643':'Neut_pct',
 '229355':'ANC_direct','229357':'ANC_direct','229358':'ALC_direct','220179':'NIBP_SBP','220180':'NIBP_DBP','220181':'NIBP_MAP',
 '220050':'ART_SBP','220051':'ART_DBP','220052':'ART_MAP','226707':'Height','226730':'Height',
 '226531':'Weight','226512':'Weight','224639':'Weight','220739':'GCS_E','223901':'GCS_M','223900':'GCS_V',
 '223835':'FiO2','220615':'Creatinine','225690':'Bilirubin'},
 'labevents':{'51301':'WBC','51300':'WBC','51265':'Platelets','51277':'RDW','50862':'Albumin','51244':'Lymph_pct','51256':'Neut_pct',
 '51133':'ALC_direct','52769':'ALC_direct','52075':'ANC_direct','50821':'pO2_candidate','50816':'FiO2','50912':'Creatinine','50885':'Bilirubin'},
 'inputevents':{k:'Vasopressor_rate' for k in ['221906','221289','221662','221653']}}
E_LAB={'wbc x 1000':'WBC','platelets x 1000':'Platelets','rdw':'RDW','albumin':'Albumin','-lymphs':'Lymph_pct','-polys':'Neut_pct','pao2':'pO2_candidate','fio2':'FiO2','creatinine':'Creatinine','total bilirubin':'Bilirubin'}
E_VITAL={'noninvasivesystolic':'NIBP_SBP','noninvasivediastolic':'NIBP_DBP','noninvasivemean':'NIBP_MAP','systemicsystolic':'ART_SBP','systemicdiastolic':'ART_DBP','systemicmean':'ART_MAP'}
E_NURSE={'non-invasive bp systolic':'NIBP_SBP','non-invasive bp diastolic':'NIBP_DBP','non-invasive bp mean':'NIBP_MAP','invasive bp systolic':'ART_SBP','invasive bp diastolic':'ART_DBP','invasive bp mean':'ART_MAP'}
COMPONENTS = sorted(set(E_LAB.values())|set(E_VITAL.values())|{v for m in M_CODES.values() for v in m.values()}|{'GCS_total','Age','Vasopressor_rate','Urine_candidate'})


def event_batches(path, size, names):
    """Keep the stored float64 clocks intact instead of round-tripping via strings.

    Raw clinical fields remain strings, as expected by the feature inventory.
    For the CSV fallback, Python float() round-trips the decimal representation
    written by stage 02 without the pandas fast decimal parser's rounding drift.
    The same integrated script supplies the extraction and audit helpers.
    """
    clocks = {OBS, AV, END, 'p6_recorded_offset_minutes'}
    names = list(dict.fromkeys(names))
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        mapping = header(path)
        original = [mapping[name] for name in names]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=size, columns=original):
            frame = batch.to_pandas()
            frame.columns = frame.columns.str.lower()
            for name in names:
                if name in clocks:
                    if not pd.api.types.is_float_dtype(frame[name]):
                        raise ValueError(f'{path}: expected floating-point clock {name}')
                else:
                    frame[name] = frame[name].astype('string')
            yield frame[names]
    else:
        for frame in batches(path, size, names):
            for name in clocks.intersection(names):
                frame[name] = frame[name].map(lambda v: float(v) if pd.notna(v) else np.nan).astype(float)
            yield frame


def update_first(dest, series):
    """Earliest available minute per stay; no double counting across sources."""
    for key,val in series.items():
        dest[key]=min(dest.get(key,math.inf),float(val))


def candidate(db,t,code,label,context,field):
    label=label.lower().strip(); context=context.lower()
    if db=='mimic':
        if t=='inputevents' and field!='rate': return None
        if t in ('labevents','chartevents') and field!='valuenum': return None
        if t=='outputevents' and field=='value' and 'urine' in label: return 'Urine_candidate'
        return M_CODES.get(t,{}).get(code)
    if t=='lab' and field=='labresult': return E_LAB.get(label)
    if t in VITAL: return E_VITAL.get(field)
    if t=='nursecharting':
        if label in E_NURSE: return E_NURSE[label]
        if 'glasgow coma score' in context:
            return {'eyes':'GCS_E','motor':'GCS_M','verbal':'GCS_V','gcs total':'GCS_total'}.get(label)
        if label=='value':
            for k,v in [('best eye response','GCS_E'),('eye opening','GCS_E'),('best motor response','GCS_M'),('motor response','GCS_M'),('best verbal response','GCS_V'),('verbal response','GCS_V'),('score (glasgow coma scale)','GCS_total')]:
                if context.startswith(k+' |'): return v
    if t=='respiratorycharting' and label in ('fio2','fio2 (%)'): return 'FiO2'
    if t=='intakeoutput' and field=='cellvaluenumeric':
        if label in ('bodyweight (kg)','bodyweight (lb)'): return 'Weight'
        if label in ('urine','urine catheter'): return 'Urine_candidate'
    if t=='infusiondrug' and field=='drugrate' and any(x in label for x in ('norepinephrine','noradrenaline','epinephrine','adrenaline','dopamine','dobutamine')):
        return 'Vasopressor_rate'
    return None


def schema(db,t,columns):
    if db=='mimic': labels=['itemid']; pairs=M_FIELDS[t]
    elif t in VITAL:
        labels=[]; pairs=[(c,None) for c in columns if not c.startswith('p6_') and c not in {'patientunitstayid','observationoffset','vitalperiodicid','vitalaperiodicid'}]
    else: labels,pairs=E_FIELDS[t]
    if not set(labels)<=set(columns): raise ValueError(f'{db}/{t}: missing label fields')
    pairs=[(v,u if u in columns else None) for v,u in pairs if v in columns]
    if not pairs: raise ValueError(f'{db}/{t}: missing value fields')
    return labels,pairs


def labels_for(b,db,t,labels,dictionary):
    if db=='mimic':
        code=b.itemid.fillna(''); label=code.map(dictionary).fillna('unmapped_itemid'); context=pd.Series('',index=b.index)
    elif labels:
        label=b[labels[0]].fillna(''); code=b[labels[1]].fillna('') if t in ('lab','customlab') else pd.Series('',index=b.index)
        context=b[labels[1:]].fillna('').agg(' | '.join,axis=1) if t not in ('lab','customlab') and len(labels)>1 else pd.Series('',index=b.index)
        if t=='lab' and 'labmeasurenameinterface' in b: context='interface_unit='+b.labmeasurenameinterface.fillna('')
    else: code=label=context=pd.Series('',index=b.index)
    return code,label,context


class Aggregate:
    def __init__(self):
        self.count=Counter(); self.stays=set(); self.numeric_stays=set(); self.first={}; self.first_numeric={}
        self.min=math.inf; self.max=-math.inf; self.total=0.0
    def add(self,g):
        v=g.number.dropna(); self.count['nonmissing']+=len(g); self.count['numeric']+=len(v)
        self.count.update(g.status.value_counts().to_dict()); self.stays.update(g[ID]); self.numeric_stays.update(g.loc[g.number.notna(),ID])
        if len(v): self.min=min(self.min,float(v.min())); self.max=max(self.max,float(v.max())); self.total+=float(v.sum())
        good=g[g.ready]; update_first(self.first,good.groupby(ID).available.min()); update_first(self.first_numeric,good[good.number.notna()].groupby(ID).available.min())
    def row(self):
        n=self.count['numeric']; return dict(events_nonmissing=self.count['nonmissing'],events_numeric=n,events_by_cutoff=self.count['by_cutoff'],events_unknown=self.count['unknown'],events_after_cutoff=self.count['after_cutoff'],patients_nonmissing=len(self.stays),patients_numeric=len(self.numeric_stays),patients_ready=len(self.first),patients_numeric_ready=len(self.first_numeric),raw_numeric_min=self.min if n else None,raw_numeric_max=self.max if n else None,raw_numeric_mean=self.total/n if n else None)


def count_at(first,eligible,t):
    return sum(k in eligible and v<=t for k,v in first.items())


def audit_source(root,db,t,cohort,expected,landmarks,size,dictionary):
    """Scan ready and quarantine partitions once, validate against manifest."""
    c=cohort.set_index(ID); cut=c._cutoff.to_dict(); pids=c[PID].to_dict()
    eligible={h:set(c.index[c._eligible_end.gt(h*60)]) for h in landmarks}
    ag=defaultdict(Aggregate); comp=defaultdict(dict); qc=Counter(); seen=set(); ready_seen=set()
    for quarantine in (False,True):
        path=locate(root/db,t+('_not_ready' if quarantine else ''))
        cols=header(path); label_fields,pairs=schema(db,t,cols)
        meta=[ID,PID,OBS,AV,STATUS,END,PRE,'p6_availability_basis','p6_recorded_offset_minutes','p6_requires_field_review']
        names=list(dict.fromkeys(meta+label_fields+[v for pair in pairs for v in pair if v]+(['labmeasurenameinterface'] if 'labmeasurenameinterface' in cols else [])))
        for b in event_batches(path,size,names):
            qc['not_ready_rows' if quarantine else 'ready_rows']+=len(b)
            if b.empty: continue
            if not b[ID].isin(c.index).all() or not b[ID].map(pids).eq(b[PID]).fillna(False).all(): raise ValueError(f'{db}/{t}: cohort identifiers disagree')
            obs=num(b[OBS]); avail=num(b[AV]); end=num(b[END]); recorded=num(b.p6_recorded_offset_minutes); bound=b[ID].map(cut); pre=b[PRE].str.lower().eq('true').fillna(False)
            valid_obs=obs.notna() & bound.notna() & obs.le(bound) & (obs.ge(0)| (pre & (db=='mimic') & (t=='chartevents') & b.get('itemid',pd.Series('',index=b.index)).isin(['226707','226730']) & obs.lt(0)))
            if db=='mimic' and t=='chartevents': valid_obs &= ~pre | obs.ge(b[ID].map(c._hospital_start))
            status=b[STATUS]; computed=pd.Series('unknown',index=b.index); computed.loc[avail.notna() & avail.le(bound)]='by_cutoff'; computed.loc[avail.gt(bound)]='after_cutoff'
            ready=status.eq('by_cutoff').fillna(False)
            # Fail closed, with aggregate-only diagnostics for each invariant.
            invalid_obs = int((~valid_obs.fillna(False)).sum())
            invalid_status = int((~status.eq(computed).fillna(False)).sum())
            wrong_partition = int((~ready.eq(not quarantine)).sum())
            if invalid_obs or invalid_status or wrong_partition:
                raise ValueError(f'{db}/{t}: temporal/partition violation '
                                 f'(partition={path.name}, invalid_observation={invalid_obs}, '
                                 f'status_mismatch={invalid_status}, wrong_partition={wrong_partition}, '
                                 f'observation_after_cutoff={int(obs.gt(bound).sum())}, '
                                 f'negative_non_height={int((obs.lt(0) & ~pre).sum())})')
            if (avail.notna() & avail.lt(obs)).any() or (recorded.notna() & ~np.isclose(avail,np.maximum(obs,recorded),equal_nan=False)).any(): raise ValueError(f'{db}/{t}: availability clock violation')
            qc.update(status.value_counts().to_dict()); qc['pre_icu_height_rows']+=int(pre.sum()); qc['interval_end_after_cutoff_rows']+=int(end.gt(bound).sum()); qc['interval_end_before_start_rows']+=int(end.lt(obs).sum()); qc['requires_field_review_rows']+=int(b.p6_requires_field_review.str.lower().eq('true').sum()); seen.update(b[ID]); ready_seen.update(b.loc[ready,ID])
            code,label,context=labels_for(b,db,t,label_fields,dictionary)
            for v,u in pairs:
                ok=b[v].notna() & b[v].str.strip().ne('')
                if not ok.any(): continue
                p=pd.DataFrame({ID:b.loc[ok,ID],'code':code[ok],'label':label[ok],'context':context[ok],'unit':b.loc[ok,u].fillna('') if u else '', 'number':num(b.loc[ok,v]),'status':status[ok],'ready':ready[ok],'available':avail[ok]})
                if t in VITAL or (db=='eicu' and not label_fields) or (t=='intakeoutput' and v.endswith('total')): p['label']=v; p['context']=''
                for key,g in p.groupby(['code','label','context','unit'],sort=False,dropna=False):
                    k=(*key,v); ag[k].add(g)
                    concept=candidate(db,t,key[0],key[1],key[2],v)
                    if concept:
                        good=g[g.ready & g.number.notna()]; update_first(comp[concept],good.groupby(ID).available.min())
    for actual,exp in [('ready_rows','exported_ready_rows'),('not_ready_rows','exported_not_ready_rows'),('after_cutoff','after_cutoff_rows'),('unknown','unknown_availability_rows'),('pre_icu_height_rows','pre_icu_height_rows'),('interval_end_after_cutoff_rows','interval_end_after_cutoff_rows')]:
        if qc[actual]!=expected[exp]: raise ValueError(f'{db}/{t}: {actual}={qc[actual]} != manifest {expected[exp]}')
    if len(seen)!=expected['patients_with_records'] or len(ready_seen)!=expected['patients_with_ready_records']: raise ValueError(f'{db}/{t}: unique stays disagree')
    inv=[]; coverage=[]
    for (code,label,ctx,unit,v),a in ag.items():
        base=dict(zip(BASE,[db,t,code,label,ctx,v,unit])); concept=candidate(db,t,code,label,ctx,v)
        inv.append(dict(**base,component_candidate=concept or '',cohort_patients=len(c),**a.row()))
        for h,e in eligible.items():
            coverage.append(dict(**base,landmark_hours=h,eligible_patients=len(e),patients_nonmissing_ready=count_at(a.first,e,h*60),patients_numeric_ready=count_at(a.first_numeric,e,h*60)))
    return dict(database=db,source_table=t,patients_with_records=len(seen),patients_with_ready_records=len(ready_seen),**dict(qc)),inv,coverage,dict(comp)


def component_report(db,c,components,landmarks):
    """Intersection of patients with at least one candidate component by time.
    No sample pairing, positivity, compatible unit or physiological checks here.
    """
    recipes={'RAR':['RDW','Albumin'],'PP_NIBP':['NIBP_SBP','NIBP_DBP'],'PP_ART':['ART_SBP','ART_DBP'],
      'ePWV_NIBP':['Age','NIBP_SBP','NIBP_DBP'],'ePWV_ART':['Age','ART_SBP','ART_DBP'],'BMI':['Height','Weight'],
      'GCS_components':['GCS_E','GCS_M','GCS_V'],'SOFA_respiratory_candidates':['pO2_candidate','FiO2'],
      'SOFA_lab_candidates':['Platelets','Bilirubin','Creatinine']}
    rows=[]; joint=[]
    for h in landmarks:
        e=set(c.loc[c._eligible_end.gt(h*60),ID]); s={k:{i for i,v in components.get(k,{}).items() if i in e and v<=h*60} for k in COMPONENTS}
        for k in COMPONENTS: rows.append(dict(database=db,landmark_hours=h,component=k,eligible_patients=len(e),patients=len(s[k])))
        anc=s['ANC_direct']|(s['WBC']&s['Neut_pct']); alc=s['ALC_direct']|(s['WBC']&s['Lymph_pct'])
        groups={k:set.intersection(*(s[x] for x in v)) for k,v in recipes.items()}
        groups.update(ANC_candidate=anc,ALC_candidate=alc,NLR=anc&alc,PLR=s['Platelets']&alc,GCS_any=groups['GCS_components']|s['GCS_total'])
        for k,ids in groups.items(): joint.append(dict(database=db,landmark_hours=h,candidate=k,eligible_patients=len(e),patients_with_all_candidate_components=len(ids),coverage_pct=100*len(ids)/len(e) if e else None))
    return rows,joint



def audit_extraction(args, extraction_dir, comm, rank, n):
    """Validate persisted extraction using the same preparation functions."""
    a = SimpleNamespace(input=extraction_dir, output=extraction_dir/'02a_audit',
                        cohorts=args.input, mimic_root=args.mimic_root,
                        eicu_root=args.eicu_root, chunksize=args.chunksize,
                        landmarks_hours=args.landmarks_hours)
    setup = None
    if rank==0:
        try:
            if a.output.exists(): raise FileExistsError(a.output)
            mf=a.input/'02_manifest.json'; m=json.loads(mf.read_text()); m1=json.loads((a.cohorts/'01_cohort_manifest.json').read_text())
            if not m['complete'] or sha(Path(__file__))!=m['script_sha256'] or sha(a.cohorts/'01_cohort_manifest.json')!=m['stage01_manifest_sha256'] or sha(a.cohorts/'icd_codes_used.json')!=m1['icd_sha256']: raise ValueError('Stage 01/02 manifest or script hash mismatch')
            if max(a.landmarks_hours)>m['horizon_hours']: raise ValueError('Landmark exceeds extraction horizon')
            dbs={x['database']:x for x in m['cohorts']}; expected={(x['database'],x['source_table']):x for x in m['sources']}
            requested = {'mimic','eicu'} if args.database == 'all' else {args.database}
            required_sources = {(db,t) for db in requested for t in (MIMIC if db == 'mimic' else EICU)}
            if set(dbs) != requested or set(expected) != required_sources or len(m['sources']) != len(required_sources):
                raise ValueError('Extraction manifest does not contain all requested sources')
            a.output.parent.mkdir(parents=True,exist_ok=True)
            cohorts={}; dictionaries={}; demo_components={}; summaries=[]; bounds=[]; demographics=[]; subtype_bounds=[]
            # Reuse exact original preparation logic. Temporary files stay on server.
            with tempfile.TemporaryDirectory(prefix='.02a_metadata_',dir=a.output.parent) as temp:
                for db in dbs:
                    root=a.mimic_root if db=='mimic' else a.eicu_root
                    c,q=prepare(db,root,a.cohorts,m1,Path(temp),SimpleNamespace(chunksize=a.chunksize,horizon_hours=m['horizon_hours'],format='csv'))
                    if q!=dbs[db]: raise ValueError(f'{db}: reconstructed cohort audit differs from stage 02')
                    original=small(locate(a.input/db,'outcomes'),a.chunksize).set_index(ID).sort_index(); rebuilt=small(locate(Path(temp)/db,'outcomes'),a.chunksize).set_index(ID).sort_index()
                    if not original.index.equals(rebuilt.index) or not original[PID].equals(rebuilt[PID]) or not np.allclose(num(original['los']),num(rebuilt['los']),rtol=0,atol=1e-10) or not num(original.mortality).equals(num(rebuilt.mortality)): raise ValueError(f'{db}: outcome mismatch')
                    demo=small(locate(a.input/db,'demographics_raw'),a.chunksize).set_index(ID).sort_index(); rebuilt_demo=small(locate(Path(temp)/db,'demographics_raw'),a.chunksize).set_index(ID).sort_index()
                    if not demo.index.equals(original.index) or not demo[PID].equals(original[PID]) or not demo.drop(columns='age_years').equals(rebuilt_demo.drop(columns='age_years')) or not np.allclose(num(demo.age_years),num(rebuilt_demo.age_years),equal_nan=True): raise ValueError(f'{db}: demographic data mismatch')
                    # The extraction cutoff is capped at 48h, but landmark eligibility is not.
                    # At 48h, stays continuing past 48h must still be eligible.
                    actual_end=c._end.copy()
                    for field in (('dischtime','deathtime') if db=='mimic' else ('hospitaldischargeoffset',)):
                        if field in c:
                            off=minutes(c[field],c._admit) if db=='mimic' else num(c[field])
                            actual_end=actual_end.where(~off.lt(actual_end),off)
                    c['_eligible_end']=actual_end.where(c._cutoff.notna())
                    if not np.allclose(c._eligible_end.clip(upper=m['horizon_hours']*60),c._cutoff,equal_nan=True): raise ValueError('Rebuilt cutoff mismatch')
                    cohorts[db]=c[[ID,PID,'_cutoff','_eligible_end','_end']+(['_hospital_start'] if db=='mimic' else [])].copy()
                    subtype_bounds.extend(subtype_landmark_report(db,c,a.landmarks_hours))
                    for v in demo.columns:
                        if v in (PID,'stroke_type'): continue
                        nonmissing=demo[v].notna() & demo[v].str.strip().ne(''); numeric_values=num(demo[v]); demographics.append(dict(database=db,field=v,patients=len(demo),nonmissing=int(nonmissing.sum()),numeric=int(numeric_values.notna().sum())))
                    demo_components[db]={'Age':{i:0. for i in demo.index[num(demo.age_years).ge(0)]}}
                    if db=='eicu':
                        # Admission anthropometrics: baseline assumption, not a verified timestamp.
                        # Absent optional fields yield no candidate coverage.
                        if 'admissionheight' in demo:
                            demo_components[db]['Height']={i:0. for i in demo.index[num(demo.admissionheight).between(100,250)]}
                        if 'admissionweight' in demo:
                            demo_components[db]['Weight']={i:0. for i in demo.index[num(demo.admissionweight).gt(0)]}
                    for group in ('all','survivors','non_survivors'):
                        o=original if group=='all' else original[num(original.mortality).eq(int(group=='non_survivors'))]
                        los=num(o.los); summaries.append(dict(database=db,group=group,patients=len(o),deaths=int(num(o.mortality).sum()),LOS_min=los.min(),LOS_q1=los.quantile(.25),LOS_median=los.median(),LOS_q3=los.quantile(.75),LOS_mean=los.mean(),LOS_max=los.max()))
                    for h in [0]+a.landmarks_hours:
                        icu=c._end.gt(h*60); good=c._eligible_end.gt(h*60); bounds.append(dict(database=db,landmark_hours=h,ICU_LOS_eligible=int(icu.sum()),eligible_strict_observation_bound=int(good.sum()),invalid_interval=int(c._cutoff.isna().sum()),excluded_by_earlier_boundary=int((icu & ~good & c._eligible_end.notna()).sum())))
                    if db=='mimic':
                        for table in ('d_items','d_labitems'):
                            d=small(locate(a.input/db,table),a.chunksize); dictionaries[table]=d.set_index('itemid').label.to_dict()
            jobs=sorted(expected,key=lambda k:sum(locate(a.input/k[0],k[1]+suffix).stat().st_size for suffix in ('','_not_ready')),reverse=True)
            assignments=[[] for _ in range(n)]; loads=[0]*n
            for db,t in jobs:
                k=min(range(n),key=lambda j:loads[j]); assignments[k].append((db,t)); loads[k]+=sum(locate(a.input/db,t+s).stat().st_size for s in ('','_not_ready'))
            setup=(None,cohorts,dictionaries,demo_components,summaries,bounds,demographics,expected,assignments,subtype_bounds)
        except Exception: setup=(traceback.format_exc(),None,None,None,None,None,None,None,None,None)
    if comm: setup=comm.bcast(setup,root=0)
    err,cohorts,dictionaries,components,summaries,bounds,demographics,expected,assignments,subtype_bounds=setup
    if err: raise RuntimeError(err)
    results=[]; errors=[]
    for db,t in assignments[rank]:
        print(f'[rank {rank}] {db}/{t}: auditing',flush=True)
        try: results.append((db,t,audit_source(a.input,db,t,cohorts[db],expected[db,t],a.landmarks_hours,a.chunksize,dictionaries.get('d_labitems' if t=='labevents' else 'd_items',{}))))
        except Exception: errors.append(f'{db}/{t}: {traceback.format_exc()}')
    gathered=comm.gather((results,errors),root=0) if comm else [(results,errors)]; error=None
    if rank==0:
        stage=None
        try:
            errors=[e for _,es in gathered for e in es]
            if errors: raise RuntimeError('\n'.join(errors))
            qcs=[]; inv=[]; cov=[]
            for group,_ in gathered:
                for db,t,(qc,items,coverage,comp) in group:
                    qcs.append(qc); inv.extend(items); cov.extend(coverage)
                    for k,v in comp.items():
                        dest=components[db].setdefault(k,{})
                        for sid,minute in v.items(): dest[sid]=min(dest.get(sid,math.inf),minute)
            cr=[]; jr=[]
            for db,c in cohorts.items():
                x,y=component_report(db,c,components[db],a.landmarks_hours); cr.extend(x); jr.extend(y)
            stage=Path(tempfile.mkdtemp(prefix='.02a_audit_',dir=a.output.parent))
            outputs={'02a_source_qc.csv':qcs,'02a_feature_inventory.csv':inv,'02a_landmark_coverage.csv':cov,'02a_component_coverage.csv':cr,'02a_joint_availability.csv':jr,'02a_landmark_eligibility.csv':bounds,'02a_outcome_summary.csv':summaries,'02a_demographic_coverage.csv':demographics,'02a_stroke_type_landmark_eligibility.csv':subtype_bounds}
            for name,rows in outputs.items(): pd.DataFrame(rows).to_csv(stage/name,index=False)
            report=dict(complete=True,stage02_manifest_sha256=sha(a.input/'02_manifest.json'),script_sha256=sha(Path(__file__)),stage02_script_sha256=sha(Path(__file__)),mpi_ranks=n,landmarks_hours=a.landmarks_hours,source_count=len(qcs),inventory_rows=len(inv),output_rows={k:len(v) for k,v in outputs.items()},notes=['Temporal clocks are read as native floating-point values from Parquet; CSV fallback uses Python float conversion. No cutoff tolerance or manifest-count relaxation.','Strict eligibility uses uncapped actual ICU exit and earlier hospital/death boundary > landmark; extraction cutoff remains capped at horizon.','Numeric raw min/max/mean include quarantine, no unit conversion or outlier filtering.','Candidate coavailability uses ready numeric observations, not same-sample/time pairing, units, validity, or scores.','Age and eICU admission height/weight assumed baseline for candidate coverage only.','Stroke type is fixed Stage 01 primary diagnosis metadata, carried in demographics_raw; the subtype eligibility table uses the same strict boundaries as overall eligibility. Mixed retained.','No patient IDs or raw measurement values are exported. Source labels and aggregate numeric summaries only.'])
            (stage/'02a_manifest.json').write_text(json.dumps(report,indent=2));
            if a.output.exists(): raise FileExistsError(a.output)
            stage.rename(a.output); print(f'Completed: {a.output}',flush=True)
        except Exception:
            if stage is not None and stage.exists(): shutil.rmtree(stage,ignore_errors=True)
            error=traceback.format_exc()
    if comm: error=comm.bcast(error,root=0)
    if error: raise RuntimeError(error)


# ===== Command-line entry point =====

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mimic-root', type=Path, default=ROOT/'mimic-iv-3_1')
    p.add_argument('--eicu-root', type=Path, default=ROOT/'eicu-2_0')
    p.add_argument('--database', choices=['all','mimic','eicu'], default='all')
    p.add_argument('--horizon-hours', type=float, default=48)
    p.add_argument('--chunksize', type=int, default=250000)
    p.add_argument('--format', choices=['parquet','csv'], default='parquet')
    p.add_argument('--landmarks-hours', type=float, nargs='+', default=None,
                   help='Audit landmarks; default: 3h increments through extraction horizon')
    p.add_argument('--skip-audit', action='store_true',
                   help='Extract only (not recommended for final experiment)')
    a = p.parse_args()
    if not math.isfinite(a.horizon_hours) or not 0 < a.horizon_hours <= 48 or a.chunksize < 1:
        p.error('Require 0 < horizon-hours <= 48 and positive chunksize')
    if a.landmarks_hours is None:
        a.landmarks_hours = [float(h) for h in range(3,49,3) if h <= a.horizon_hours]
        if not a.landmarks_hours:
            a.landmarks_hours = [a.horizon_hours]
    a.landmarks_hours = sorted(set(a.landmarks_hours))
    if any(not math.isfinite(h) or not 0 < h <= a.horizon_hours for h in a.landmarks_hours):
        p.error('Audit landmarks must be positive, finite, and within extraction horizon')
    if int(pd.__version__.split('.')[0]) < 2: p.error('pandas >= 2 required')
    if a.format == 'parquet':
        try: import pyarrow.parquet
        except ImportError: p.error('Parquet requires pyarrow; install it or explicitly use --format csv')
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD; rank, n = comm.Get_rank(), comm.Get_size()
    except ImportError:
        if any(k in os.environ for k in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','PMIX_RANK')):
            raise RuntimeError('mpi4py required under MPI')
        comm, rank, n = None, 0, 1
    a.input = a.input.resolve(); a.output = a.output.resolve()
    mf = a.input/'01_cohort_manifest.json'
    roots = {'mimic': a.mimic_root, 'eicu': a.eicu_root}
    dbs = [db for db in roots if a.database in ('all', db)]
    setup = None; stage = None
    if rank == 0:
        try:
            if a.output.exists(): raise FileExistsError(f'Output already exists: {a.output}')
            manifest = json.loads(mf.read_bytes())
            if manifest['diagnosis_mode'] != 'primary' or manifest['index_policy'] != 'first_recorded_icu_before_icd_los_and_outcome' or manifest['max_icu_days'] is not None:
                raise ValueError('Expected unrestricted primary first recorded ICU cohort')
            if sha(a.input/'icd_codes_used.json') != manifest['icd_sha256']:
                raise ValueError('ICD configuration hash mismatch')
            a.output.parent.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix='.02_events_', dir=a.output.parent))
            cohorts = {}; cohort_audit = []
            for db in dbs:
                c, qc = prepare(db, roots[db], a.input, manifest, stage, a)
                cohorts[db] = c; cohort_audit.append(qc)
            # Greedy balancing by compressed source bytes; each table scanned by one rank.
            jobs = []
            for db in dbs:
                for t, spec in (MIMIC if db == 'mimic' else EICU).items():
                    path = locate(roots[db]/spec[0], t)
                    jobs.append((path.stat().st_size, db, t))
            loads = [0]*n; assignments = [[] for _ in range(n)]
            for size, db, t in sorted(jobs, reverse=True):
                k = min(range(n), key=lambda i: loads[i]); loads[k] += size; assignments[k].append((db,t))
            setup = (None, stage, cohorts, cohort_audit, assignments)
        except Exception:
            if stage is not None: shutil.rmtree(stage, ignore_errors=True)
            setup = (traceback.format_exc(), None, None, None, None)
    if comm: setup = comm.bcast(setup, root=0)
    error, stage, cohorts, cohort_audit, assignments = setup
    if error: raise RuntimeError(error)
    results = []
    for db, table in assignments[rank]:
        print(f'[rank {rank}] {db}/{table}: extracting', flush=True)
        try:
            qc = extract(db, table, roots[db], cohorts[db], stage, a)
            results.append(qc)
            print(f'[rank {rank}] {db}/{table}: {qc["exported_ready_rows"]:,} by cutoff; {qc["exported_not_ready_rows"]:,} quarantined', flush=True)
        except Exception:
            results.append(dict(database=db, source_table=table, status='error', error=traceback.format_exc()))
    all_results = comm.gather(results, root=0) if comm else [results]
    error = None
    if rank == 0:
        try:
            sources = [x for group in all_results for x in group]
            sources.sort(key=lambda x:(x['database'],x['source_table']))
            pd.DataFrame(sources).to_csv(stage/'02_source_audit.csv', index=False)
            pd.DataFrame([{k:v for k,v in x.items() if k != 'stroke_type_counts'} for x in cohort_audit]).to_csv(stage/'02_cohort_audit.csv', index=False)
            type_rows = [dict(database=x['database'], stroke_type=kind, **values)
                         for x in cohort_audit for kind,values in x['stroke_type_counts'].items()]
            pd.DataFrame(type_rows).to_csv(stage/'02_stroke_type_counts.csv',index=False)
            expected_sources = {(db,t) for db in dbs for t in (MIMIC if db == 'mimic' else EICU)}
            complete = (len(sources) == len(expected_sources)
                        and {(x['database'],x['source_table']) for x in sources} == expected_sources
                        and all(x['status']=='ok' for x in sources))
            report = dict(complete=complete, stage01_manifest_sha256=sha(mf), script_sha256=sha(Path(__file__)),
                          horizon_hours=a.horizon_hours, chunksize=a.chunksize, mpi_ranks=n, format=a.format,
                          raw_schema='source-native columns (lower-case names, strings) plus typed p6 metadata',
                          availability='max(observation, recorded) when known; vital observation proxy only; unknown/late stored separately',
                          pre_icu_height='MIMIC 226707/226730, same hospital admission, from admittime to before ICU admission',
                          warning='Restricted raw data, not predictors. No automated field-level leakage protection, harmonization, or derived scores. Never use outcomes, raw text, future interval fields or quarantine directly as predictors.',
                          stroke_type_policy='Fixed primary-diagnosis subtype from Stage 01; demographics_raw metadata only; mixed retained; not automatically a predictor.',
                          cohorts=cohort_audit, sources=sources,
                          integrated_audit_requested=not a.skip_audit,
                          integrated_audit_directory=None if a.skip_audit else '02a_audit')
            (stage/'02_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            if not complete:
                failed = stage.with_name(stage.name+'_failed'); stage.rename(failed)
                error = f'Extraction failed; inspect {failed}/02_source_audit.csv'
        except Exception:
            error = traceback.format_exc()
    if comm: error = comm.bcast(error, root=0)
    if error: raise RuntimeError(error)



    # The extraction manifest is frozen before audit (its hash is recorded by QC).
    # All ranks enter the audit together; publication happens only after success.
    try:
        if not a.skip_audit:
            audit_extraction(a, stage, comm, rank, n)
    except Exception:
        error = traceback.format_exc()
    audit_errors = comm.gather(error, root=0) if comm else [error]
    error = None
    if rank == 0:
        try:
            failures = [e for e in audit_errors if e]
            if failures:
                (stage/'02_audit_error.txt').write_text(failures[0], encoding='utf-8')
                failed = stage.with_name(stage.name+'_failed')
                stage.rename(failed)
                raise RuntimeError(f'Audit failed; inspect {failed}/02_audit_error.txt')
            summary = dict(complete=True, extraction_complete=True,
                           audit_status='skipped' if a.skip_audit else 'passed',
                           stage02_manifest_sha256=sha(stage/'02_manifest.json'),
                           audit_manifest_sha256=None if a.skip_audit else sha(stage/'02a_audit'/'02a_manifest.json'))
            (stage/'02_run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            if a.output.exists():
                raise FileExistsError(a.output)
            stage.rename(a.output)
            print(f'Completed: {a.output}', flush=True)
        except Exception:
            error = traceback.format_exc()
    if comm:
        error = comm.bcast(error, root=0)
    if error:
        raise RuntimeError(error)


if __name__ == '__main__':
    main()
