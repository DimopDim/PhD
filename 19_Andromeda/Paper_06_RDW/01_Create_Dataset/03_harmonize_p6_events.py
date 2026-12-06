#!/usr/bin/env python3
"""P6 Stage 03 — dictionary, harmonization, QC and versioned event ledger.

One executable; the four original scientific sub-stages retain their own
namespaces, output contracts and manifests. Stage 02 must be the integrated
extractor/auditor with its original SHA-256. No model features or scores are
computed here. Run with --use-provisional to authorize the existing proposals.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import tempfile
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

# ===== 03a: build_feature_dictionary =====

def _stage03a_namespace():
    KEY = ['database','source_table','itemid_or_type','label','label_context','value_field','unit']
    LANDMARKS = list(range(3,49,3))
    STATS = 'min;median;mean;max'
    # Each lab rule specifies exact MIMIC item ID/label and exact eICU labTypeID/name.
    # Blood chemistry, hematology and coagulation: do not merge other specimens by name.
    LAB = '''WBC|hematology|K/uL|51301:White Blood Cells|3:WBC x 1000
Platelets|hematology|K/uL|51265:Platelet Count|3:platelets x 1000
RDW|hematology|%|51277:RDW|3:RDW
Albumin|chemistry|g/dL|50862:Albumin|1:albumin
Lymphocytes_pct|hematology|%|51244:Lymphocytes|3:-lymphs
Neutrophils_pct|hematology|%|51256:Neutrophils|3:-polys
ANC_direct|hematology|K/uL|52075:Absolute Neutrophil Count| 
ALC_direct|hematology|K/uL|51133:Absolute Lymphocyte Count;52769:Absolute Lymphocyte Count| 
RBC|hematology|M/uL|51279:Red Blood Cells|3:RBC
Hemoglobin|hematology|g/dL|51222:Hemoglobin|3:Hgb
Hematocrit|hematology|%|51221:Hematocrit|3:Hct
MCH|hematology|pg|51248:MCH|3:MCH
MCHC|hematology|g/dL|51249:MCHC|3:MCHC
MCV|hematology|fL|51250:MCV|3:MCV
RDW_SD|hematology|fL|52172:RDW-SD| 
MPV|hematology|fL| |3:MPV
Monocytes_pct|hematology|%|51254:Monocytes|3:-monos
Eosinophils_pct|hematology|%|51200:Eosinophils|3:-eos
Basophils_pct|hematology|%|51146:Basophils|3:-basos
Sodium|chemistry|mmol/L|50983:Sodium|1:sodium
Potassium|chemistry|mmol/L|50971:Potassium|1:potassium
Chloride|chemistry|mmol/L|50902:Chloride|1:chloride
Bicarbonate|chemistry|mmol/L|50882:Bicarbonate|1:bicarbonate
Anion_Gap|chemistry|mmol/L|50868:Anion Gap|1:anion gap
BUN|renal|mg/dL|51006:Urea Nitrogen|1:BUN
Creatinine|renal|mg/dL|50912:Creatinine|1:creatinine
Glucose|chemistry|mg/dL|50931:Glucose|1:glucose
Glucose_Fingerstick|chemistry|mg/dL| |4:bedside glucose
Calcium_Total|chemistry|mg/dL|50893:Calcium, Total|1:calcium
Calcium_Ionized|blood_gas|mmol/L|50808:Free Calcium|1:ionized calcium
Magnesium|chemistry|mg/dL|50960:Magnesium|1:magnesium
Phosphate|chemistry|mg/dL|50970:Phosphate|1:phosphate
ALT|hepatic|U/L|50861:Alanine Aminotransferase (ALT)|1:ALT (SGPT)
AST|hepatic|U/L|50878:Asparate Aminotransferase (AST)|1:AST (SGOT)
ALP|hepatic|U/L|50863:Alkaline Phosphatase|1:alkaline phos.
Bilirubin_Total|hepatic|mg/dL|50885:Bilirubin, Total|1:total bilirubin
Bilirubin_Direct|hepatic|mg/dL|50883:Bilirubin, Direct|1:direct bilirubin
Protein_Total|chemistry|g/dL|50976:Protein, Total|1:total protein
Lactate|chemistry|mmol/L|50813:Lactate|1:lactate
LDH|chemistry|U/L|50954:Lactate Dehydrogenase (LD)|1:LDH
CK|cardiac|U/L|50910:Creatine Kinase (CK)|1:CPK
CK_MB|cardiac|ng/mL|50911:Creatine Kinase, MB Isoenzyme|1:CPK-MB
Troponin_T|cardiac|ng/mL|51003:Troponin T|1:troponin - T
Troponin_I|cardiac|ng/mL| |1:troponin - I
Cholesterol_Total|lipids|mg/dL|50907:Cholesterol, Total|1:total cholesterol
HDL|lipids|mg/dL|50904:Cholesterol, HDL|1:HDL
LDL|lipids|mg/dL|50905:Cholesterol, LDL, Calculated|1:LDL
Triglycerides|lipids|mg/dL|51000:Triglycerides|1:triglycerides
HbA1c|chemistry|%|50852:% Hemoglobin A1c| 
PT|coagulation|s|51274:PT|3:PT
INR|coagulation|ratio|51237:INR(PT)|3:PT - INR
PTT|coagulation|s|51275:PTT|3:PTT
Fibrinogen|coagulation|mg/dL|51214:Fibrinogen, Functional|3:fibrinogen
CRP|inflammation|mg/L|50889:C-Reactive Protein|4:CRP
Ammonia|hepatic|umol/L|50866:Ammonia|4:ammonia
TSH|endocrine|uIU/mL|50993:Thyroid Stimulating Hormone|4:TSH
Lipase|chemistry|U/L|50956:Lipase|1:lipase
Amylase|chemistry|U/L|50867:Amylase|1:amylase
Ferritin|hematology|ng/mL|50924:Ferritin|3:Ferritin
Iron|hematology|ug/dL|50952:Iron|3:Fe
Transferrin|hematology|mg/dL|50998:Transferrin|3:transferrin
Vitamin_B12|hematology|pg/mL|51010:Vitamin B12|3:Vitamin B12
Haptoglobin|hematology|mg/dL|50935:Haptoglobin|3:haptoglobin
Osmolality|chemistry|mOsm/kg|50964:Osmolality, Measured|4:serum osmolality
pH_blood|blood_gas|ratio|50820:pH|7:pH
pCO2_blood|blood_gas|mmHg|50818:pCO2|7:paCO2
pO2_blood|blood_gas|mmHg|50821:pO2|7:paO2
Base_Excess|blood_gas|mmol/L|50802:Base Excess|7:Base Excess
FiO2|respiratory|%|50816:Oxygen|7:FiO2'''
    # Chart IDs and labels are exact. Keep clinically distinct modalities separate.
    CHART = '''Heart_Rate|vitals|bpm|220045:Heart Rate
Respiratory_Rate|vitals|breaths/min|220210:Respiratory Rate
SpO2|vitals|%|220277:O2 saturation pulseoxymetry
Temperature|vitals|C|223761:Temperature Fahrenheit;223762:Temperature Celsius
NIBP_SBP|hemodynamics|mmHg|220179:Non Invasive Blood Pressure systolic
NIBP_DBP|hemodynamics|mmHg|220180:Non Invasive Blood Pressure diastolic
NIBP_MAP|hemodynamics|mmHg|220181:Non Invasive Blood Pressure mean
ART_SBP|hemodynamics|mmHg|220050:Arterial Blood Pressure systolic
ART_DBP|hemodynamics|mmHg|220051:Arterial Blood Pressure diastolic
ART_MAP|hemodynamics|mmHg|220052:Arterial Blood Pressure mean
CVP|hemodynamics|mmHg|220074:Central Venous Pressure
PA_SBP|hemodynamics|mmHg|220059:Pulmonary Artery Pressure systolic
PA_DBP|hemodynamics|mmHg|220060:Pulmonary Artery Pressure diastolic
PA_MAP|hemodynamics|mmHg|220061:Pulmonary Artery Pressure mean
CPP|neurology|mmHg|227066:Cerebral Perfusion Pressure
GCS_E|neurology|score|220739:GCS - Eye Opening
GCS_M|neurology|score|223901:GCS - Motor Response
GCS_V|neurology|score|223900:GCS - Verbal Response
Weight|anthropometry|kg|226531:Admission Weight (lbs.);224639:Daily Weight;226512:Admission Weight (Kg)
Height|anthropometry|cm|226707:Height;226730:Height (cm)
WBC|hematology|K/uL|220546:WBC
Platelets|hematology|K/uL|227457:Platelet Count
ANC_direct|hematology|K/uL|229357:Absolute Count - Neuts;229355:Absolute Neutrophil Count
ALC_direct|hematology|K/uL|229358:Absolute Count - Lymphs
Lymphocytes_pct|hematology|%|225641:Differential-Lymphs
Neutrophils_pct|hematology|%|225643:Differential-Neuts
Albumin|chemistry|g/dL|227456:Albumin
Hemoglobin|hematology|g/dL|220228:Hemoglobin
Hematocrit|hematology|%|220545:Hematocrit (serum)
Sodium|chemistry|mmol/L|220645:Sodium (serum)
Potassium|chemistry|mmol/L|227442:Potassium (serum)
Chloride|chemistry|mmol/L|220602:Chloride (serum)
Bicarbonate|chemistry|mmol/L|227443:HCO3 (serum)
Anion_Gap|chemistry|mmol/L|227073:Anion gap
BUN|renal|mg/dL|225624:BUN
Creatinine|renal|mg/dL|220615:Creatinine (serum)
Glucose|chemistry|mg/dL|220621:Glucose (serum)
Glucose_Fingerstick|chemistry|mg/dL|225664:Glucose finger stick (range 70-100)
Bilirubin_Total|hepatic|mg/dL|225690:Total Bilirubin
Magnesium|chemistry|mg/dL|220635:Magnesium
FiO2|respiratory|%|223835:Inspired O2 Fraction
O2_Flow|respiratory|L/min|223834:O2 Flow
PEEP_set|respiratory|cmH2O|220339:PEEP set
Tidal_Volume_observed|respiratory|mL|224685:Tidal Volume (observed)
Minute_Ventilation|respiratory|L/min|224687:Minute Volume
Respiratory_Rate_total|respiratory|breaths/min|224690:Respiratory Rate (Total)
Ventilator_Rate_set|respiratory|breaths/min|224688:Respiratory Rate (Set)
Peak_Inspiratory_Pressure|respiratory|cmH2O|224695:Peak Insp. Pressure
Mean_Airway_Pressure|respiratory|cmH2O|224697:Mean Airway Pressure
Plateau_Pressure|respiratory|cmH2O|224696:Plateau Pressure
Pain_Score|neurology|score|223791:Pain Level
RASS|neurology|score|228096:Richmond-RAS Scale'''
    # Native fields: blank inventory units are not generic permission to guess units.
    # Native source conventions documented in eICU table definitions; unit assumptions
    # are explicit and must be confirmed for device-specific pressure fields.
    PERIODIC = '''Heart_Rate|vitals|bpm|heartrate
Respiratory_Rate|vitals|breaths/min|respiration
SpO2|vitals|%|sao2
Temperature|vitals|C|temperature
ART_SBP|hemodynamics|mmHg|systemicsystolic
ART_DBP|hemodynamics|mmHg|systemicdiastolic
ART_MAP|hemodynamics|mmHg|systemicmean
CVP|hemodynamics|mmHg|cvp
ETCO2|respiratory|mmHg|etco2
ICP|neurology|mmHg|icp
PA_SBP|hemodynamics|mmHg|pasystolic
PA_DBP|hemodynamics|mmHg|padiastolic
PA_MAP|hemodynamics|mmHg|pamean'''
    APERIODIC = '''NIBP_SBP|hemodynamics|mmHg|noninvasivesystolic
NIBP_DBP|hemodynamics|mmHg|noninvasivediastolic
NIBP_MAP|hemodynamics|mmHg|noninvasivemean'''
    # Nurse labels are matched together with their complete label_context.
    NURSE = '''Temperature|vitals|C|Temperature (C)|Temperature | Vital Signs|C
Temperature|vitals|C|Temperature (F)|Temperature | Vital Signs|F
Heart_Rate|vitals|bpm|Heart Rate|Heart Rate | Vital Signs|bpm
Respiratory_Rate|vitals|breaths/min|Respiratory Rate|Respiratory Rate | Vital Signs|breaths/min
SpO2|vitals|%|O2 Saturation|O2 Saturation | Vital Signs|%
NIBP_SBP|hemodynamics|mmHg|Non-Invasive BP Systolic|Non-Invasive BP | Vital Signs|mmHg
NIBP_DBP|hemodynamics|mmHg|Non-Invasive BP Diastolic|Non-Invasive BP | Vital Signs|mmHg
NIBP_MAP|hemodynamics|mmHg|Non-Invasive BP Mean|Non-Invasive BP | Vital Signs|mmHg
ART_SBP|hemodynamics|mmHg|Invasive BP Systolic|Invasive BP | Vital Signs|mmHg
ART_DBP|hemodynamics|mmHg|Invasive BP Diastolic|Invasive BP | Vital Signs|mmHg
ART_MAP|hemodynamics|mmHg|Invasive BP Mean|Invasive BP | Vital Signs|mmHg
GCS_E|neurology|score|Eyes|Glasgow coma score | Scores|score
GCS_M|neurology|score|Motor|Glasgow coma score | Scores|score
GCS_V|neurology|score|Verbal|Glasgow coma score | Scores|score
GCS_total_direct|neurology|score|GCS Total|Glasgow coma score | Scores|score
Pain_Score|neurology|score|Pain Score|Pain Score/Goal | Scores|score
Glucose_Fingerstick|chemistry|mg/dL|Bedside Glucose|Bedside Glucose | Vital Signs and Infusions|mg/dL
CVP|hemodynamics|mmHg|CVP|CVP | Vital Signs|mmHg
ICP|neurology|mmHg|ICP|ICP | Vital Signs|mmHg
CPP|neurology|mmHg|CPP|CPP | Vital Signs|mmHg
ETCO2|respiratory|mmHg|End Tidal CO2|End Tidal CO2 | Vital Signs|mmHg
PA_SBP|hemodynamics|mmHg|PA Systolic|PA | Vital Signs|mmHg
PA_DBP|hemodynamics|mmHg|PA Diastolic|PA | Vital Signs|mmHg
PA_MAP|hemodynamics|mmHg|PA Mean|PA | Vital Signs|mmHg'''
    # Respiratory settings with absent units are review-only until native convention
    # and measurement vs setting are verified; do not merge set/observed tidal volume.
    RESP = '''FiO2|respiratory|%|FiO2|respFlowSettings
PEEP_set|respiratory|cmH2O|PEEP|respFlowSettings
Tidal_Volume_set|respiratory|mL|Tidal Volume (set)|respFlowSettings
Ventilator_Rate_set|respiratory|breaths/min|Vent Rate|respFlowSettings
Respiratory_Rate_total|respiratory|breaths/min|Total RR|respFlowPtVentData
Mean_Airway_Pressure|respiratory|cmH2O|Mean Airway Pressure|respFlowPtVentData
Minute_Ventilation|respiratory|L/min|Exhaled MV|respFlowPtVentData
Plateau_Pressure|respiratory|cmH2O|Plateau Pressure|respFlowPtVentData
Peak_Inspiratory_Pressure|respiratory|cmH2O|Peak Insp. Pressure|respFlowPtVentData
O2_Flow|respiratory|L/min|LPM O2|respFlowSettings'''


    def norm(s):
        return ' '.join(str(s).strip().lower().split())

    def uid(s):
        # Audit CSV may serialize an integral identifier as 220045.0.
        return re.sub(r'^(\d+)\.0+$', r'\1', str(s).strip())

    def un(s):
        return re.sub(r'\s+', '', str(s).lower().replace('µ','u').replace('μ','u').replace('°','').replace('&#176;',''))

    # Unit aliases express mathematical equivalence only, not inferred conversions
    # based on the observed magnitude of an individual value.
    ALIASES = {
     'K/uL':'k/ul k/mcl k/mm3 k/cmm k/cumm /nl th/mm3 th/cmm th/cumm th/ul thou/cumm thou/cmm thou/ul ths/ul 10(3)/mcl 10(3)mcl x10^3/ul x10(3)/mcl x(10)3/ul 10e3/mcl 10e3/ul x10e3/ul 10*3/ul *10^3/ul 1000/cmm bil/l k/mmcu x103/ul 10^9/l',
     'M/uL':'m/ul m/mcl m/mm3 m/cmm /pl mil/mm3 mil/ul mil/mcl mil/cmm mill/cumm mill/cmm mill/ul mi/cumm 10(6)/mcl x10^6/ul x10(6)/mcl x(10)6/ul 10e6/mcl 10e6/ul 10*6/ul *10^6/ul m/mmcu x106/ul 10^12/l',
     '%':'% percent %cv %wbc', 'mmol/L':'mmol/l meq/l',
     'g/dL':'g/dl gm/dl g/dlrbc', 'mg/dL':'mg/dl', 'U/L':'u/l iu/l units/l unit/l',
     's':'s sec seconds secs', 'ratio':'ratio inr pt/inr units unit', 'mmHg':'mmhg',
     'bpm':'bpm beats/min', 'breaths/min':'breaths/min insp/min /min bpm',
     'C':'c degc celsius', 'kg':'kg kgs', 'cm':'cm', 'cmH2O':'cmh2o', 'L/min':'l/min lpm',
     'mL':'ml mls', 'mOsm/kg':'mosm/kg mosm/kgh2o', 'uIU/mL':'uiu/ml mcu/ml',
     'ug/dL':'ug/dl mcg/dl', 'umol/L':'umol/l mcmol/l', 'score':'score points',
     'pg':'pg', 'fL':'fl', 'ng/mL':'ng/ml', 'pg/mL':'pg/ml', 'mg/L':'mg/l'
    }

    def conversion(raw, target, concept):
        """Return (scale, offset) or None; unknown/inconsistent units stay in review."""
        u = un(raw)
        if u and u in {un(x) for x in ALIASES.get(target,target).split()}:
            # Percent of WBC applies only to differential counts, CV only to RDW.
            if u == '%wbc' and not concept.endswith('_pct'): return None
            if u == '%cv' and concept != 'RDW': return None
            if u == 'meq/l' and concept not in {'Sodium','Potassium','Chloride','Bicarbonate','Anion_Gap','Base_Excess'}: return None
            return (1.,0.)
        if target=='C' and u in {'f','degf','fahrenheit'}: return (5/9,-32*5/9)
        if target=='kg' and u in {'lb','lbs','lbs.','pounds'}: return (.45359237,0.)
        if target=='cm' and u in {'in','inch','inches'}: return (2.54,0.)
        if target=='g/dL' and u=='g/l': return (.1,0.)
        if target=='mg/L' and u=='mg/dl': return (10.,0.)
        if target=='ng/mL' and u in {'ng/l','pg/ml'}: return (.001,0.)
        if target=='umol/L' and concept=='Ammonia' and u in {'ug/dl','mcg/dl'}: return (10/17.031,0.)
        if target=='mmol/L' and concept=='Calcium_Ionized' and u=='mg/dl': return (10/40.078,0.)
        if target=='%' and concept=='FiO2' and u in {'fraction','ratio'}: return (100.,0.)
        if target=='K/uL' and u in {'cells/ul','#/ul','/ul','cells/mm3'}: return (.001,0.)
        if target=='ratio' and concept in {'INR','pH_blood'} and not u: return (1.,0.)
        if target=='score' and not u: return (1.,0.)
        return None


    def rules():
        out = {}
        def add(db,t,id,label,context,field,concept,category,target,native='',special=''):
            k=(db,t,uid(id),norm(label),norm(context),field)
            if k in out: raise ValueError(f'Duplicate curated rule: {k}')
            out[k]=dict(feature_name=concept,clinical_category=category,target_unit=target,
                        native_unit=native,special_review=special)
        for line in LAB.splitlines():
            c,cat,u,m,e=line.split('|')
            for db,t,field,items in [('mimic','labevents','valuenum',m),('eicu','lab','labresult',e)]:
                for item in items.strip().split(';') if items.strip() else []:
                    i,l=item.split(':',1)
                    special='Confirm specimen type before using as arterial measurement' if c in {'pO2_blood','pCO2_blood','pH_blood','Base_Excess'} else ''
                    if c=='FiO2': special='Confirm oxygen field and percent vs fraction convention'
                    if c=='LDL': special='Confirm comparability of measured vs calculated LDL'
                    if c=='Neutrophils_pct' and db=='eicu': special='Confirm -polys corresponds to segmented neutrophils; document band handling'
                    add(db,t,i,l,'',field,c,cat,u,special=special)
        for line in CHART.splitlines():
            c,cat,u,items=line.split('|')
            for item in items.split(';'):
                i,l=item.split(':',1)
                special='Confirm percent vs fraction; no magnitude-only conversion' if c=='FiO2' else ''
                native={'226531':'lbs','226512':'kg','226730':'cm'}.get(i,'')
                add('mimic','chartevents',i,l,'','valuenum',c,cat,u,native=native,special=special)
        for t,block in [('vitalperiodic',PERIODIC),('vitalaperiodic',APERIODIC)]:
            for line in block.splitlines():
                c,cat,u,l=line.split('|')
                special='Verify device-specific native pressure units' if c in {'CVP','ICP','PA_SBP','PA_DBP','PA_MAP','ETCO2'} else ''
                add('eicu',t,'',l,'',l,c,cat,u,native=u,special=special)
        for line in NURSE.splitlines():
            c,cat,u,l,ctx,kind,native=line.split('|')
            add('eicu','nursecharting','',l,ctx+' | '+kind,'nursingchartvalue',c,cat,u,native=native)
        for line in RESP.splitlines():
            c,cat,u,l,ctx=line.split('|')
            add('eicu','respiratorycharting','',l,ctx,'respchartvalue',c,cat,u,native=u,
                special='Verify native unit and setting versus observed measurement')
        return out


    def sha(data): return hashlib.sha256(data).hexdigest()


    def read_inputs(path):
        """Accept either the server output directory or the user-uploaded flat ZIP."""
        names=['02a_manifest.json','02a_feature_inventory.csv','02a_landmark_coverage.csv',
               '02a_landmark_eligibility.csv','02a_demographic_coverage.csv',
               '02a_stroke_type_landmark_eligibility.csv']
        if path.is_dir(): data={n:(path/n).read_bytes() for n in names}
        else:
            with zipfile.ZipFile(path) as z:
                data={n:z.read(n) for n in names}
        import io
        frames={n:pd.read_csv(io.BytesIO(data[n]),dtype=str,keep_default_na=False) for n in names[1:]}
        manifest=json.loads(data[names[0]])
        if not manifest.get('complete') or manifest.get('landmarks_hours')!=LANDMARKS:
            raise ValueError('Stage 02a must be complete with landmarks 3, 6, ..., 48 hours.')
        for n,f in frames.items():
            if len(f)!=manifest['output_rows'][n]: raise ValueError(f'Manifest row count mismatch: {n}')
        return frames,manifest,{n:sha(b) for n,b in data.items()}


    def metadata(events):
        """Optional extracted dictionaries: never open a patient-level table."""
        out={}; hashes={}
        if events is None: return out,hashes
        for t in ['d_labitems','d_items']:
            p=events/'mimic'/f'{t}.parquet'
            if p.exists(): df=pd.read_parquet(p)
            else:
                p=events/'mimic'/f'{t}.csv.gz'
                if not p.exists(): raise FileNotFoundError(f'Extracted dictionary not found: {t}')
                df=pd.read_csv(p,dtype=str,keep_default_na=False)
            df.columns=df.columns.str.lower()
            if not {'itemid','label'}<=set(df): raise ValueError(f'Invalid dictionary: {t}')
            df['itemid']=df.itemid.map(uid)
            if df.itemid.duplicated().any(): raise ValueError(f'Duplicate dictionary itemid: {t}')
            out[t]=df.fillna('').set_index('itemid').to_dict('index'); hashes[t]=sha(p.read_bytes())
        return out,hashes


    def classify(row, rulebook, meta):
        db,t,i,l,ctx,f,u=(row[k] for k in KEY)
        k=(db,t,uid(i),norm(l),'' if t=='lab' else norm(ctx),f)
        r=rulebook.get(k)
        out=dict(feature_name='',clinical_category='',target_unit='',native_unit='',
                 source_unit_basis='',conversion_scale='',conversion_offset='',
                 conversion_rule='',feature_type='',aggregation='',source_priority='',
                 decision='review_unmapped',reason='No exact curated rule; retain for review',
                 dictionary_fluid='',dictionary_category='',dictionary_verified=False,
                 approval_status='pending')
        if r is None:
            # These fields duplicate the primary numeric representation; never merge
            # them as additional independent numeric observations.
            if (t in {'chartevents','labevents'} and f=='value' and rulebook.get((*k[:-1],'valuenum'))) or (t=='lab' and f=='labresulttext' and rulebook.get((*k[:-1],'labresult'))):
                out.update(decision='exclude_numeric_duplicate',reason='Use primary numeric field; keep original text for QA, not as another numeric observation')
            elif re.search(r'\balarm(s)?\b|\bdesat limit\b',norm(l+' '+ctx)):
                out.update(decision='exclude_alarm',reason='Alarm/limit is not the measured physiological value')
            elif t in {'inputevents','outputevents','procedureevents','infusiondrug','intakeoutput','respiratorycare'}:
                out.update(decision='review_intervention',reason='Requires source-specific dose/amount/interval or categorical semantics; not a point measurement')
            return out
        c,cat,target,native=(r[x] for x in ['feature_name','clinical_category','target_unit','native_unit'])
        out.update(feature_name=c,clinical_category=cat,target_unit=target,native_unit=native,
                   feature_type='ordinal' if target=='score' else 'continuous',
                   aggregation='latest_available' if c=='Height' else 'score_specific_review' if target=='score' else STATS,
                   source_priority=1 if t in {'labevents','lab','vitalaperiodic','vitalperiodic'} else 2)
        reasons=[]
        if r['special_review']: reasons.append(r['special_review'])
        if db=='mimic':
            dt='d_labitems' if t=='labevents' else 'd_items'
            if dt in meta:
                entry=meta[dt].get(uid(i))
                if not entry or norm(entry['label'])!=norm(l): reasons.append('Extracted dictionary ID/label mismatch')
                else:
                    out.update(dictionary_verified=True,dictionary_fluid=entry.get('fluid',''),dictionary_category=entry.get('category',''))
                    if t=='labevents' and norm(entry.get('fluid','')) not in {'blood'}: reasons.append('Blood specimen not confirmed in d_labitems')
                    if t=='chartevents' and norm(entry.get('linksto','chartevents'))!='chartevents': reasons.append('d_items linksto mismatch')
                    if t=='chartevents' and not native and entry.get('unitname',''):
                        native=str(entry['unitname']); out['native_unit']=native
            else: out['dictionary_verified']=False
        interface=ctx.split('=',1)[1] if t=='lab' and ctx.startswith('interface_unit=') else ''
        actual=u or interface or native
        cv=conversion(actual,target,c)
        basis='system_unit' if t=='lab' and u else 'interface_unit' if t=='lab' and interface else 'explicit_unit' if u else 'native_field_convention' if native else 'dimensionless_or_missing'
        if t=='lab' and u and interface:
            other=conversion(interface,target,c)
            if cv is None or other is None or cv!=other:
                reasons.append('System/interface units differ or cannot be reconciled explicitly')
        if cv is None: reasons.append('Unknown or incompatible unit')
        else:
            out.update(conversion_scale=cv[0],conversion_offset=cv[1],conversion_rule='identity' if cv==(1.,0.) else 'x * scale + offset',source_unit_basis=basis)
        if int(row['patients_numeric_ready'])==0: reasons.append('No ready numeric measurements in this inventory row')
        out.update(decision='review_rule' if reasons else 'proposed_exact',reason='; '.join(reasons) if reasons else 'Exact source match and explicit unit rule; human approval pending')
        return out


    def derived_specs():
        # Not calculated here: dependency and temporal rules are made explicit.
        items=[('ANC','ANC_direct OR WBC + Neutrophils_pct','K/uL','Same blood specimen/compatible time; direct preferred'),
               ('ALC','ALC_direct OR WBC + Lymphocytes_pct','K/uL','Same blood specimen/compatible time; direct preferred'),
               ('NLR','ANC + ALC','ratio','Matched samples, positive denominator'),('PLR','Platelets + ALC','ratio','Matched samples, positive denominator'),
               ('RAR','RDW + Albumin','%/(g/dL)','Explicit compatible pairing; positive albumin'),('BMI','Height + Weight','kg/m2','Height available by time of calculation; no future backfill'),
               ('PP_NIBP','NIBP_SBP + NIBP_DBP','mmHg','Same modality and measurement time'),('PP_ART','ART_SBP + ART_DBP','mmHg','Same modality and measurement time'),
               ('ePWV_NIBP','Age + NIBP_SBP + NIBP_DBP','m/s','Zhao et al. 2025 equation; paired pressure'),('ePWV_ART','Age + ART_SBP + ART_DBP','m/s','Same equation; arterial sensitivity analysis'),
               ('GCS','GCS_total_direct OR GCS_E + GCS_M + GCS_V','score','Validate scoring, intubation and component timing'),
               ('SOFA','PaO2/FiO2 + respiratory support + Platelets + Bilirubin_Total + MAP/vasopressors + GCS + Creatinine/Urine output','score','Time-aware component and interval rules; missing not automatically normal'),
               ('PDW','Measured PDW','pending','Not identified in inventory; no substitute from MPV/RDW')]
        return pd.DataFrame(items,columns=['feature_name','dependencies','target_unit','method_review'])


    def build(args):
        frames,manifest,hashes=read_inputs(args.input)
        inv=frames['02a_feature_inventory.csv'].copy(); cov=frames['02a_landmark_coverage.csv'].copy()
        elig=frames['02a_landmark_eligibility.csv'].copy(); demo=frames['02a_demographic_coverage.csv'].copy()
        meta,meta_hash=metadata(args.events)
        for d in (inv,cov):
            d['itemid_or_type']=d.itemid_or_type.map(uid)
            # Keep raw label/context/units untouched for exact joins and provenance.
        if inv.duplicated(KEY).any() or cov.duplicated(KEY+['landmark_hours']).any(): raise ValueError('Duplicate source keys in audit')
        cov['landmark_hours']=pd.to_numeric(cov.landmark_hours,errors='raise').astype(int)
        elig['landmark_hours']=pd.to_numeric(elig.landmark_hours,errors='raise').astype(int)
        if set(cov.landmark_hours)!=set(LANDMARKS) or len(cov)!=len(inv)*len(LANDMARKS): raise ValueError('Incomplete landmark coverage')
        for col in ['patients_numeric_ready','patients_nonmissing_ready','eligible_patients']:
            cov[col]=pd.to_numeric(cov[col],errors='raise').astype(int)
        elig['eligible_strict_observation_bound']=pd.to_numeric(elig.eligible_strict_observation_bound,errors='raise').astype(int)
        cov=cov.merge(elig[['database','landmark_hours','eligible_strict_observation_bound']],on=['database','landmark_hours'],how='left',validate='many_to_one')
        if not cov.eligible_patients.eq(cov.eligible_strict_observation_bound).all() or (cov.patients_numeric_ready>cov.eligible_patients).any() or (cov.patients_numeric_ready<0).any(): raise ValueError('Inconsistent coverage denominator or numerator')
        rb=rules(); decisions=pd.DataFrame([classify(row,rb,meta) for row in inv.to_dict('records')])
        full=pd.concat([inv.reset_index(drop=True),decisions],axis=1)
        full.insert(0,'mapping_id',[sha(json.dumps(list(row),ensure_ascii=False).encode())[:20] for row in full[KEY].itertuples(index=False,name=None)])
        if full.mapping_id.duplicated().any(): raise ValueError('Duplicate mapping IDs')
        # Cross-database exact label overlap is a review hint, never a mapping.
        label_sets={db:set(g.label.map(norm)) for db,g in full.groupby('database')}
        full['exact_label_in_other_database']=[norm(l) in label_sets.get('eicu' if db=='mimic' else 'mimic',set()) for db,l in zip(full.database,full.label)]
        proposed=full[full.decision.eq('proposed_exact')].copy()
        mcols=['mapping_id']+KEY+['feature_name','clinical_category','target_unit','decision','approval_status','conversion_scale','conversion_offset','source_unit_basis','source_priority','dictionary_verified','dictionary_fluid','dictionary_category','reason','feature_type','aggregation']
        joined=cov.merge(full[mcols],on=KEY,how='left',validate='many_to_one')
        if joined.mapping_id.isna().any(): raise ValueError('Coverage row without inventory mapping')
        joined['coverage_pct']=100*joined.patients_numeric_ready/joined.eligible_patients.replace(0,float('nan'))
        # Only bounds on pre-cleaning union coverage can be inferred from marginals.
        g=joined[joined.decision.eq('proposed_exact')].groupby(['feature_name','database','landmark_hours'],as_index=False).agg(
            source_rows=('mapping_id','size'),eligible_patients=('eligible_patients','first'),
            coverage_lower_patients=('patients_numeric_ready','max'),coverage_upper_patients=('patients_numeric_ready','sum'))
        g['coverage_upper_patients']=g[['coverage_upper_patients','eligible_patients']].min(axis=1)
        for b in ['lower','upper']: g[f'coverage_{b}_pct']=100*g[f'coverage_{b}_patients']/g.eligible_patients.replace(0,float('nan'))
        presence=proposed.groupby(['feature_name','clinical_category','target_unit','database']).size().unstack(fill_value=0).reset_index()
        for db in ['mimic','eicu']:
            if db not in presence: presence[db]=0
        presence['common_exact_proposal']=(presence.mimic>0)&(presence.eicu>0)
        presence['approval_status']='pending'
        # A direct count may be present only in MIMIC; it is still needed for derived ratios.
        baseline_map={('mimic','age_years'):('Age','years'),('eicu','age_years'):('Age','years'),('mimic','gender'):('Gender','category'),('eicu','gender'):('Gender','category'),('mimic','race'):('Ethnicity','category'),('eicu','ethnicity'):('Ethnicity','category'),('eicu','admissionheight'):('Height','cm'),('eicu','admissionweight'):('Weight','kg')}
        demo['feature_name']=[baseline_map.get((d,f),('',''))[0] for d,f in zip(demo.database,demo.field)]
        demo['target_unit']=[baseline_map.get((d,f),('',''))[1] for d,f in zip(demo.database,demo.field)]
        demo['decision']=demo.feature_name.map(lambda x:'proposed_baseline' if x else 'review_unmapped')
        demo['approval_status']='pending'; demo['note']='Confirm baseline availability; harmonize age top-coding, sex/gender and ethnicity categories; no future backfill'
        review=full[full.decision.str.startswith('review')].copy()
        review['review_priority']=review.apply(lambda r: 0 if r['feature_name'] or r['component_candidate'] else 1 if r['exact_label_in_other_database'] else 2,axis=1)
        review=review.assign(_n=pd.to_numeric(review.patients_numeric_ready)).sort_values(['review_priority','_n'],ascending=[True,False]).drop(columns='_n')
        files={'03a_feature_dictionary.csv':full,'03a_exact_proposals.csv':proposed[mcols],
               '03a_review_queue.csv':review,'03a_concept_summary.csv':presence,
               '03a_source_landmark_coverage.csv':joined,'03a_concept_coverage_bounds.csv':g,
               '03a_baseline_dictionary.csv':demo,'03a_derived_specs.csv':derived_specs(),
               '03a_outcome_dictionary.csv':pd.DataFrame([('LOS','target','days','Total ICU LOS; constant across rows; never predictor'),('Mortality','target','0/1','In-hospital mortality; constant across rows; never predictor')],columns=['feature_name','role','unit','definition'])}
        if args.output.exists(): raise FileExistsError(f'Output already exists: {args.output}')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        temp=Path(tempfile.mkdtemp(prefix='.03a_',dir=args.output.parent))
        try:
            for n,d in files.items(): d.to_csv(temp/n,index=False)
            summary=dict(complete=True,stage='03a',script_sha256=sha(Path(__file__).read_bytes()),input_sha256=hashes,
                         stage02_manifest_sha256=manifest['stage02_manifest_sha256'],dictionary_sha256=meta_hash,
                         landmarks_hours=LANDMARKS,expected_dataset_rows=elig[elig.landmark_hours.gt(0)].groupby('database').eligible_strict_observation_bound.sum().astype(int).to_dict(),
                         decisions={k:int(v) for k,v in full.decision.value_counts().items()},
                         proposed_concepts=int(presence.feature_name.nunique()),common_exact_proposed_concepts=int(presence.common_exact_proposal.sum()),
                         output_rows={n:len(d) for n,d in files.items()},
                         notes=['All mappings are provisional; no approval or event transformation performed.',
                                'Concept coverage is bounded from source-level marginal counts, not measured union or post-cleaning coverage.',
                                'No missing-unit magnitude heuristic; eICU unit conflicts are reviewed. MIMIC dictionary verification is optional at preview, mandatory before application.',
                                'Stage 03b must verify specimen metadata, temporal availability, validity ranges and duplicate policy.',
                                'Unmatched labels and interventions preserved in review queue. Source priority is a proposal, not a deduplication rule.'])
            (temp/'03a_manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
            temp.rename(args.output)
        except BaseException:
            shutil.rmtree(temp,ignore_errors=True); raise
        print(json.dumps({k:summary[k] for k in ['decisions','proposed_concepts','common_exact_proposed_concepts','expected_dataset_rows']},indent=2))
        print(f'Completed: {args.output}')

    return SimpleNamespace(**{k: v for k, v in locals().items() if not k.startswith("_")})


# ===== 03b: harmonize_p6_events =====

def _stage03b_namespace():
    ID, PID = 'p6_stay_id', 'p6_patient_id'
    OBS, AV, REC = 'p6_event_offset_minutes', 'p6_available_offset_minutes', 'p6_recorded_offset_minutes'
    KEY = ['itemid_or_type', 'label', 'label_context', 'value_field', 'unit']
    LANDMARKS = list(range(3, 49, 3))
    POINT_SOURCES = {('mimic','chartevents'), ('mimic','labevents'), ('eicu','lab'), ('eicu','nursecharting'), ('eicu','vitalperiodic'), ('eicu','vitalaperiodic')}
    # Broad screening limits, not normal ranges or diagnostic cutoffs. All rejected
    # observations remain in stage 02; no clipping or magnitude-based unit guesses.
    RANGES = {'Temperature':(25,45), 'Heart_Rate':(1,350), 'Respiratory_Rate':(0,120),
              'SpO2':(0,100), 'Height':(100,250), 'Weight':(2,500),
              'NIBP_SBP':(1,350), 'ART_SBP':(1,350), 'NIBP_DBP':(1,250), 'ART_DBP':(1,250),
              'NIBP_MAP':(1,300), 'ART_MAP':(1,300), 'GCS_E':(1,4), 'GCS_M':(1,6),
              'GCS_V':(1,5), 'GCS_total_direct':(3,15), 'RASS':(-5,4), 'Pain_Score':(0,10)}
    INTEGER = {'GCS_E','GCS_M','GCS_V','GCS_total_direct','RASS'}
    COLS = [PID, ID, 'database','source_table','source_row_number','source_record_id','specimen_id',
            'mapping_id','feature_name','target_unit','source_priority','source_unit','raw_numeric_value','value',
            OBS,REC,AV,'p6_availability_basis','p6_pre_icu_height','quality_flag']
    SOFA_PARTS = ['respiration','coagulation','liver','cardiovascular','cns','renal']




    def read_json(path):
        return json.loads(path.read_text())


    def numeric(s):
        x = pd.to_numeric(s, errors='coerce').astype(float)
        return x.where(np.isfinite(x))


    def load_mappings(path, use_provisional):
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        if d.mapping_id.duplicated().any() or d.duplicated(['database','source_table']+KEY).any():
            raise ValueError('Duplicate dictionary mapping/key')
        exact = d[d.decision.eq('proposed_exact')].copy()
        if not use_provisional:
            exact = exact[exact.approval_status.eq('approved')].copy()
        else:
            exact = exact[exact.approval_status.isin(['approved','pending'])].copy()
        if exact.empty: raise ValueError('No eligible mappings; use --use-provisional explicitly for pending exact proposals')
        if not set(zip(exact.database, exact.source_table)) <= POINT_SOURCES:
            raise ValueError('Non-point source present in exact mapping set; requires separate review')
        if not exact.loc[exact.database.eq('mimic'),'dictionary_verified'].str.lower().eq('true').all():
            raise ValueError('Unverified MIMIC dictionary mapping')
        if not exact.loc[exact.source_table.eq('labevents'),'dictionary_fluid'].str.lower().eq('blood').all():
            raise ValueError('MIMIC laboratory mapping not documented as blood')
        for col in ['conversion_scale','conversion_offset','source_priority']:
            exact[col] = pd.to_numeric(exact[col], errors='raise')
            if not np.isfinite(exact[col]).all(): raise ValueError(f'Nonfinite mapping field {col}')
        if not exact.conversion_scale.gt(0).all(): raise ValueError('Nonpositive conversion scale')
        if exact.feature_name.eq('').any() or exact.target_unit.eq('').any() or exact.groupby('feature_name').target_unit.nunique().gt(1).any():
            raise ValueError('Missing or inconsistent target concept/unit')
        return d, exact


    def valid_value(g):
        x = g.value; name = g.feature_name
        good = x.notna() & np.isfinite(x)
        for feature,(lo,hi) in RANGES.items():
            m = name.eq(feature); good &= ~m | x.between(lo,hi)
        good &= ~name.str.endswith('_pct') | x.between(0,100)
        good &= ~name.isin(INTEGER) | x.eq(x.round())
        # Concentrations, counts, durations and ratios cannot be negative. Do not
        # impose an arbitrary upper limit on the general laboratory catalogue.
        positive_units = {'K/uL','M/uL','g/dL','mg/dL','mg/L','ng/mL','ug/dL','umol/L','U/L','uIU/mL','pg/mL','pg','fL','s','ratio','mmol/L','mOsm/kg'}
        good &= ~(g.target_unit.isin(positive_units) & ~name.isin(['Anion_Gap','Base_Excess'])) | x.ge(0)
        return good.fillna(False)


    def empty_events():
        strings = set(COLS)-{'source_row_number','source_priority','raw_numeric_value','value',OBS,REC,AV,'p6_pre_icu_height'}
        return pd.DataFrame({c:pd.Series(dtype='string' if c in strings else 'int64' if c in ('source_row_number','source_priority') else 'bool' if c=='p6_pre_icu_height' else 'float64') for c in COLS})


    def transform_batch(audit, b, db, table, maps, dictionary, label_fields, pairs, first_row):
        # Build exactly the same seven-field keys as the 02a inventory. Never
        # fuzzy-match names, infer blank units or merge system/interface units.
        code,label,context = audit.labels_for(b, db, table, label_fields, dictionary)
        count = []; parts = []
        raw_ids = {'labevents':'labevent_id','lab':'labid','nursecharting':'nursingchartid','vitalperiodic':'vitalperiodicid','vitalaperiodic':'vitalaperiodicid'}
        source_id = b.get(raw_ids.get(table,''), pd.Series('',index=b.index)).fillna('')
        specimen = b.get('specimen_id',pd.Series('',index=b.index)).fillna('')
        for field,unitfield in pairs:
            rules = maps[maps.value_field.eq(field)]
            if rules.empty: continue
            p = pd.DataFrame({'itemid_or_type':code,'label':label,'label_context':context,'value_field':field,
                              'unit':b[unitfield].fillna('') if unitfield else '', 'row':np.arange(len(b))})
            if table in audit.VITAL:
                p['label']=field; p['label_context']=''
            g = p.merge(rules[KEY+['mapping_id','feature_name','target_unit','source_priority','conversion_scale','conversion_offset']],on=KEY,how='inner',validate='many_to_one')
            if g.empty: continue
            idx = g.row.to_numpy(); raw = b.iloc[idx].reset_index(drop=True)
            present = raw[field].notna() & raw[field].str.strip().ne('')
            g = g.loc[present].reset_index(drop=True); raw = raw.loc[present].reset_index(drop=True); idx = idx[present.to_numpy(dtype=bool)]
            if g.empty: continue
            g['raw_numeric_value'] = numeric(raw[field]); g['value'] = g.raw_numeric_value*g.conversion_scale+g.conversion_offset
            good = valid_value(g)
            # An intubated verbal response may be encoded as 1 in MIMIC. Preserve
            # the numeric observation but flag it for GCS-specific review in 04.
            flag = pd.Series('',index=g.index,dtype='string')
            if table=='chartevents' and 'value' in raw:
                intubated = raw['value'].fillna('').str.contains(r'\bETT\b|intubat|trach',case=False,regex=True)
                flag.loc[g.feature_name.eq('GCS_V') & intubated] = 'verbal_intubation_review'
            g['numeric_valid'] = g.raw_numeric_value.notna(); g['accepted'] = good
            for mid, group in g.groupby('mapping_id'):
                count.append((mid,len(group),int(group.numeric_valid.sum()),int(group.accepted.sum())))
            if not good.any(): continue
            out = pd.DataFrame({PID:raw[PID],ID:raw[ID],'database':db,'source_table':table,
                'source_row_number':first_row+idx,'source_record_id':source_id.iloc[idx].to_numpy(),
                'specimen_id':specimen.iloc[idx].to_numpy(),'mapping_id':g.mapping_id,'feature_name':g.feature_name,
                'target_unit':g.target_unit,'source_priority':g.source_priority,'source_unit':g.unit,
                'raw_numeric_value':g.raw_numeric_value,'value':g.value,OBS:raw[OBS],REC:raw[REC],AV:raw[AV],
                'p6_availability_basis':raw.p6_availability_basis,'p6_pre_icu_height':raw.p6_pre_icu_height.str.lower().eq('true').fillna(False),'quality_flag':flag})
            out = out.loc[good,COLS].astype(empty_events().dtypes.to_dict())
            parts.append(out)
        return pd.concat(parts,ignore_index=True) if parts else empty_events(), count


    def process_source(ref, audit, args, stage, db, table, maps, cohort, dictionary, expected):
        path = ref.locate(args.input/db,table); cols=ref.header(path)
        labels,pairs = audit.schema(db,table,cols)
        pairs=[p for p in pairs if p[0] in set(maps.value_field)]
        if set(maps.value_field)!=set(v for v,_ in pairs): raise ValueError('Mapping field missing in source')
        meta=[PID,ID,OBS,REC,AV,'p6_availability_basis','p6_availability_status','p6_pre_icu_height']
        optional=[x for x in ('specimen_id','labevent_id','labid','nursingchartid','vitalperiodicid','vitalaperiodicid','labmeasurenameinterface','value') if x in cols]
        names=list(dict.fromkeys(meta+labels+[x for pair in pairs for x in pair if x]+optional))
        c=cohort.set_index(ID); rows=0; accepted=0; tally={}
        target=stage/db/(table+('.parquet' if args.format=='parquet' else '.csv.gz')); sink=ref.Sink(target,args.format)
        try:
            for b in audit.event_batches(ref,path,args.chunksize,names):
                b=b.reset_index(drop=True); cut=b[ID].map(c._cutoff)
                pre=b.p6_pre_icu_height.str.lower().eq('true').fillna(False)
                good=(b[ID].map(c[PID]).eq(b[PID]) & b.p6_availability_status.eq('by_cutoff') & b[OBS].notna() & b[AV].notna() & b[AV].ge(b[OBS]) & b[AV].le(cut) & b[OBS].le(cut))
                if db=='mimic' and table=='chartevents':
                    good &= b[OBS].ge(0) | (pre & b.itemid.isin(['226707','226730']) & b[OBS].ge(b[ID].map(c._hospital_start)))
                else: good &= b[OBS].ge(0) & ~pre
                if not good.fillna(False).all(): raise ValueError(f'{db}/{table}: invalid ready observation')
                out, counts=transform_batch(audit,b,db,table,maps,dictionary,labels,pairs,rows)
                rows+=len(b); accepted+=len(out)
                if len(out): sink.write(out)
                for mid,n,nn,na in counts:
                    x=tally.setdefault(mid,[0,0,0]); x[0]+=n; x[1]+=nn; x[2]+=na
            if not sink.started: sink.write(empty_events())
        finally: sink.close()
        if rows!=expected['exported_ready_rows']:
            raise ValueError(f'{db}/{table}: expected {expected["exported_ready_rows"]} ready rows, read {rows}')
        report=[]
        for r in maps.itertuples():
            n,nn,na=tally.get(r.mapping_id,[0,0,0]); report.append(dict(database=db,source_table=table,mapping_id=r.mapping_id,feature_name=r.feature_name,target_unit=r.target_unit,matched_nonmissing=n,numeric=nn,accepted=na,rejected_non_numeric=n-nn,rejected_range=nn-na))
        return dict(database=db,source_table=table,ready_rows_read=rows,accepted_events=accepted,mappings=len(maps)),report


    def prepare_cohorts(ref,a,m,stage):
        mf=a.cohorts/'01_cohort_manifest.json'; m1=read_json(mf)
        if ref.sha(mf)!=m['stage01_manifest_sha256'] or ref.sha(a.cohorts/'icd_codes_used.json')!=m1['icd_sha256']:
            raise ValueError('Stage 01 provenance mismatch')
        cohorts={}; dictionaries={}; expected={v['database']:v for v in m['cohorts']}
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            for db,root in [('mimic',a.mimic_root),('eicu',a.eicu_root)]:
                c,q=ref.prepare(db,root,a.cohorts,m1,Path(tmp),SimpleNamespace(chunksize=a.chunksize,horizon_hours=48,format='csv'))
                if q!=expected[db]: raise ValueError('Rebuilt cohort audit mismatch: '+db)
                end=c._end.copy()
                for field in (('dischtime','deathtime') if db=='mimic' else ('hospitaldischargeoffset',)):
                    if field in c:
                        off=ref.minutes(c[field],c._admit) if db=='mimic' else numeric(c[field]); end=end.where(~off.lt(end),off)
                c['_eligible_end']=end.where(c._cutoff.notna())
                if not np.allclose(c._eligible_end.clip(upper=2880),c._cutoff,equal_nan=True): raise ValueError('Cutoff mismatch')
                original=ref.small(ref.locate(a.input/db,'outcomes'),a.chunksize).set_index(ID).sort_index()
                rebuilt=ref.small(ref.locate(Path(tmp)/db,'outcomes'),a.chunksize).set_index(ID).sort_index()
                if not original.index.equals(rebuilt.index) or not original[PID].equals(rebuilt[PID]) or not np.allclose(numeric(original.los),numeric(rebuilt.los),rtol=0,atol=1e-10) or not numeric(original.mortality).equals(numeric(rebuilt.mortality)):
                    raise ValueError('Outcomes mismatch: '+db)
                demo=ref.small(ref.locate(a.input/db,'demographics_raw'),a.chunksize,[ID,PID,'stroke_type']).set_index(ID).sort_index()
                expected_demo=c[[ID,PID,'stroke_type']].astype('string').set_index(ID).sort_index()
                if not demo.equals(expected_demo):
                    raise ValueError('Stroke type metadata mismatch: '+db)
                cohorts[db]=c
                # Preserve stage 02 baseline and outcomes as separate restricted files.
                for name in ('outcomes','demographics_raw'):
                    src=ref.locate(a.input/db,name); shutil.copy2(src,stage/db/src.name)
            for name in ('d_items','d_labitems'):
                path=ref.locate(a.input/'mimic',name); d=ref.small(path,a.chunksize); dictionaries[name]=d.set_index('itemid').label.to_dict()
        return cohorts,dictionaries


    def sofa_reference(ref,a,stage,cohort):
        """Export hourly retrospective reference and last completed hour per landmark.

    No claim of chart/store-time availability, full 24 h early lookback, or
    comparability with eICU. Never put this table into the harmonized events.
    """
        path=a.mimic_sofa; names=ref.header(path)
        needed={'stay_id','endtime','sofa_24hours'}
        if not needed<=set(names): raise ValueError('Expected hourly SOFA export: stay_id, endtime, sofa_24hours')
        optional=[x for x in ['subject_id','hadm_id','hr','starttime']+SOFA_PARTS+[x+'_24hours' for x in SOFA_PARTS] if x in names]
        c=cohort.set_index(ID); parts=[]; total=0
        for b in ref.batches(path,a.chunksize,sorted(needed)+optional):
            total+=len(b); b=b[b.stay_id.isin(c.index)].copy()
            if b.empty: continue
            for k in ('subject_id','hadm_id'):
                if k in b and not b[k].eq(b.stay_id.map(c[k])).fillna(False).all(): raise ValueError('SOFA cohort ID mismatch')
            b['end_offset_minutes']=ref.minutes(b.endtime,b.stay_id.map(c._admit))
            if b.end_offset_minutes.isna().any(): raise ValueError('Invalid SOFA endtime for cohort')
            b=b[b.end_offset_minutes.ge(0)&b.end_offset_minutes.le(b.stay_id.map(c._cutoff))].copy()
            if not b.empty: parts.append(b)
        if not parts: raise ValueError('No SOFA reference rows within cohort/time bounds')
        data=pd.concat(parts,ignore_index=True).rename(columns={'stay_id':ID})
        for col in ['sofa_24hours']+[x for x in SOFA_PARTS+[x+'_24hours' for x in SOFA_PARTS] if x in data]:
            raw=data[col]; x=numeric(raw); maximum=24 if col=='sofa_24hours' else 4
            if (raw.notna() & (~x.between(0,maximum)|x.ne(x.round()))).any(): raise ValueError('Invalid SOFA score/component: '+col)
            data[col]=x
        # Fail on conflicting duplicate hourly values; do not select maximum.
        keys=[ID,'end_offset_minutes']; scorecols=[x for x in data if x=='sofa_24hours' or x in SOFA_PARTS or x in [s+'_24hours' for s in SOFA_PARTS]]
        if data.groupby(keys)[scorecols].nunique(dropna=False).gt(1).any().any(): raise ValueError('Conflicting SOFA rows at same hour')
        data=data.drop_duplicates(keys).sort_values(keys)
        data['reference_only']=True; data['full_post_admission_24h_elapsed']=data.end_offset_minutes.ge(1440)
        target=stage/'mimic'/'sofa_reference'; target.mkdir()
        ref.save(data,target/'hourly_sofa_reference',a.format)
        output=[]; coverage=[]; base24={}
        for h in LANDMARKS:
            eligible=c.index[c._eligible_end.gt(h*60)]
            sel=data[data[ID].isin(eligible)&data.end_offset_minutes.le(h*60)&data.end_offset_minutes.gt(h*60-60)].drop_duplicates(ID,keep='last').set_index(ID)
            if h==24: base24=sel.sofa_24hours.to_dict()
            r=pd.DataFrame({ID:eligible,'landmark_hours':h}); r['SOFA_reference_rolling']=r[ID].map(sel.sofa_24hours); r['reference_end_offset_minutes']=r[ID].map(sel.end_offset_minutes)
            r['SOFA_reference_first24h']=r[ID].map(base24) if h>=24 else np.nan
            r['early_incomplete_lookback']=h<24; r['reference_end_before_24h']=r.reference_end_offset_minutes.lt(1440).where(r.reference_end_offset_minutes.notna()).astype('boolean'); r['reference_only']=True
            coverage.append(dict(landmark_hours=h,eligible_patients=len(r),rolling_reference_nonmissing=int(r.SOFA_reference_rolling.notna().sum()),first24h_reference_nonmissing=int(r.SOFA_reference_first24h.notna().sum()),early_incomplete_lookback=h<24))
            output.append(r)
        ref.save(pd.concat(output,ignore_index=True),target/'landmark_sofa_reference',a.format)
        pd.DataFrame(coverage).to_csv(stage/'03b_sofa_reference_coverage.csv',index=False)
        return dict(path=str(path),sha256=ref.sha(path),rows_scanned=total,hourly_rows=len(data),landmark_rows=sum(len(r) for r in output),reference_only=True,availability='endtime only; no source storetime guarantee; not eligible as predictor without further review')



    def run(a, ref, audit, comm, rank, n):
        stage=None; setup=None
        if rank==0:
            try:
                if a.output.exists(): raise FileExistsError(a.output)
                m=read_json(a.input/'02_manifest.json'); ma=read_json(a.audit/'02a_manifest.json'); md=read_json(a.dictionary/'03a_manifest.json')
                h2=ref.sha(a.input/'02_manifest.json')
                if not all(x['complete'] for x in (m,ma,md)) or m['horizon_hours']!=48 or ma['landmarks_hours']!=LANDMARKS or md['landmarks_hours']!=LANDMARKS or ma['stage02_manifest_sha256']!=h2 or md['stage02_manifest_sha256']!=h2 or ref.sha(a.extract_script)!=m['script_sha256'] or ref.sha(a.audit_script)!=ma['script_sha256']:
                    raise ValueError('Upstream stage/script/horizon mismatch')
                for name,h in md['input_sha256'].items():
                    if ref.sha(a.audit/name)!=h: raise ValueError('03a input hash mismatch: '+name)
                for name,h in md['dictionary_sha256'].items():
                    if ref.sha(ref.locate(a.input/'mimic',name))!=h: raise ValueError('MIMIC dictionary hash mismatch: '+name)
                allmaps,maps=load_mappings(a.dictionary/'03a_feature_dictionary.csv',a.use_provisional)
                if len(allmaps)!=md['output_rows']['03a_feature_dictionary.csv']: raise ValueError('03a dictionary row count mismatch')
                a.output.parent.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.03b_',dir=a.output.parent))
                for db in ('mimic','eicu'): (stage/db).mkdir()
                cohorts,dictionaries=prepare_cohorts(ref,a,m,stage)
                verify_subtype_eligibility(ref, cohorts, a.audit, LANDMARKS)
                for db,c in cohorts.items():
                    if sum(int(c._eligible_end.gt(h*60).sum()) for h in LANDMARKS)!=md['expected_dataset_rows'][db]: raise ValueError('Landmark count mismatch: '+db)
                expected={(v['database'],v['source_table']):v for v in m['sources']}
                jobs=sorted(set(zip(maps.database,maps.source_table)),key=lambda k:ref.locate(a.input/k[0],k[1]).stat().st_size,reverse=True)
                # Assign the SOFA reference as a separate task, not a feature source.
                if not a.skip_sofa_reference:
                    if not a.mimic_sofa.is_file(): raise FileNotFoundError(a.mimic_sofa)
                    jobs.append(('mimic','sofa_reference'))
                assignments=[[] for _ in range(n)]; loads=[0]*n
                for db,t in jobs:
                    j=min(range(n),key=lambda x:loads[x]); assignments[j].append((db,t)); loads[j]+=(a.mimic_sofa if t=='sofa_reference' else ref.locate(a.input/db,t)).stat().st_size
                maps.to_csv(stage/'03b_applied_mappings.csv',index=False)
                pd.DataFrame([dict(feature_name=k,lower=v[0],upper=v[1]) for k,v in sorted(RANGES.items())]).to_csv(stage/'03b_screening_ranges.csv',index=False)
                setup=(None,stage,cohorts,dictionaries,maps,expected,assignments)
            except Exception:
                if stage is not None: shutil.rmtree(stage,ignore_errors=True)
                setup=(traceback.format_exc(),None,None,None,None,None,None)
        if comm: setup=comm.bcast(setup,root=0)
        error,stage,cohorts,dictionaries,maps,expected,assignments=setup
        if error: raise RuntimeError(error)
        results=[]; errors=[]; sofa=None
        for db,t in assignments[rank]:
            print(f'[rank {rank}] {db}/{t}: processing',flush=True)
            try:
                if t=='sofa_reference': sofa=sofa_reference(ref,a,stage,cohorts[db]); continue
                r=process_source(ref,audit,a,stage,db,t,maps[maps.database.eq(db)&maps.source_table.eq(t)],cohorts[db],dictionaries.get('d_labitems' if t=='labevents' else 'd_items',{}),expected[db,t]); results.append(r)
            except Exception: errors.append(f'{db}/{t}: {traceback.format_exc()}')
        gathered=comm.gather((results,errors,sofa),root=0) if comm else [(results,errors,sofa)]
        error=None
        if rank==0:
            try:
                errors=[e for _,es,_ in gathered for e in es]
                if errors: raise RuntimeError('\n'.join(errors))
                reports=[x for rs,_,_ in gathered for x in rs]; sofas=[s for _,_,s in gathered if s is not None]
                q=pd.DataFrame([v for _,rs in reports for v in rs]); q.to_csv(stage/'03b_mapping_qc.csv',index=False)
                pd.DataFrame([s for s,_ in reports]).to_csv(stage/'03b_source_qc.csv',index=False)
                if len(q)!=len(maps) or q.mapping_id.duplicated().any(): raise ValueError('Mapping audit incomplete')
                check=q.merge(maps[['mapping_id','events_by_cutoff']],on='mapping_id',validate='one_to_one')
                mismatch=check.matched_nonmissing.ne(pd.to_numeric(check.events_by_cutoff,errors='raise'))
                if mismatch.any():
                    raise ValueError('Mapping ready-count mismatch against 02a inventory: '+str(check.loc[mismatch,['mapping_id','matched_nonmissing','events_by_cutoff']].head(20).to_dict('records')))
                meta=dict(complete=True,stage='03b',script_sha256=ref.sha(Path(__file__)),stage02_manifest_sha256=ref.sha(a.input/'02_manifest.json'),stage02a_manifest_sha256=ref.sha(a.audit/'02a_manifest.json'),stage03a_manifest_sha256=ref.sha(a.dictionary/'03a_manifest.json'),dictionary_sha256=ref.sha(a.dictionary/'03a_feature_dictionary.csv'),mpi_ranks=n,landmarks_hours=LANDMARKS,provisional=a.use_provisional,applied_mappings=len(maps),accepted_events=int(q.accepted.sum()),sofa_reference=sofas[0] if sofas else None,notes=['Point-source mapping only; no quarantine read, no intervention fields or unreviewed rules applied.','All raw observations retained in stage 02. Screening ranges provisional; rejected counts are reported.','Source rows retained for later specimen-aware and cross-source deduplication; no blind same-value/timestamp collapse.','Demographics and outcomes copied separately, not final predictors.','MIMIC SOFA reference separate from event files; no claims about real-time availability or cross-database comparability.','SOFA reconstruction, ratio pairing, categorical harmonization and final landmark aggregation not performed.'])
                (stage/'03b_manifest.json').write_text(json.dumps(meta,indent=2)); 
                if a.output.exists(): raise FileExistsError(a.output)
                stage.rename(a.output); print('Completed:',a.output,flush=True)
            except Exception:
                error=traceback.format_exc(); shutil.rmtree(stage,ignore_errors=True)
        if comm: error=comm.bcast(error,root=0)
        if error: raise RuntimeError(error)

    return SimpleNamespace(**{k: v for k, v in locals().items() if not k.startswith("_")})


# ===== 03c: audit_harmonized_events =====

def _stage03c_namespace():
    ID='p6_stay_id'; PID='p6_patient_id'
    OBS='p6_event_offset_minutes'; AV='p6_available_offset_minutes'; REC='p6_recorded_offset_minutes'
    F='feature_name'; V='value'; SRC='source_table'; MID='mapping_id'; UNIT='target_unit'
    LANDMARKS=list(range(3,49,3))
    DBS=('mimic','eicu')
    COLS=[ID,PID,'database',SRC,'source_row_number','source_record_id','specimen_id',MID,F,UNIT,'source_priority','raw_numeric_value',V,OBS,REC,AV,'p6_availability_basis','p6_pre_icu_height','quality_flag']
    PAIR_SPECS={
     'PP_NIBP':['NIBP_SBP','NIBP_DBP'], 'PP_ART':['ART_SBP','ART_DBP'],
     'GCS_components':['GCS_E','GCS_M','GCS_V'],
     'ANC_from_pct':['WBC','Neutrophils_pct'], 'ALC_from_pct':['WBC','Lymphocytes_pct'],
     'NLR_from_pct':['Neutrophils_pct','Lymphocytes_pct'],
     'NLR_direct':['ANC_direct','ALC_direct'], 'PLR_direct':['Platelets','ALC_direct'],
     'PLR_from_pct':['Platelets','WBC','Lymphocytes_pct'], 'RAR':['RDW','Albumin'],
     'PF_ratio':['PaO2','FiO2']}
    SOFA_REQ={'respiration':['PaO2','FiO2','Respiratory_support'], 'coagulation':['Platelets'],
     'liver':['Bilirubin_Total'], 'cardiovascular':['MAP_any','Vasopressor_rate'],
     'cns':['GCS_any'], 'renal':['Creatinine','Urine_output']}


    def sha(path):
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
        return h.hexdigest()




    def read_json(path): return json.loads(path.read_text())


    def locate(root,name):
        matches=[root/(name+x) for x in ('.parquet','.csv.gz','.csv') if (root/(name+x)).is_file()]
        if len(matches)!=1: raise ValueError(f'Expected exactly one {name} file in {root}; got {len(matches)}')
        return matches[0]


    def batches(path,columns,size):
        """Preserve native clocks. CSV fallback uses round-trip floating parser."""
        if path.suffix=='.parquet':
            import pyarrow.parquet as pq
            pf=pq.ParquetFile(path)
            missing=set(columns)-set(pf.schema_arrow.names)
            if missing: raise ValueError(f'Missing columns: {missing}')
            for b in pf.iter_batches(batch_size=size,columns=columns): yield b.to_pandas()
        else:
            numeric={OBS,AV,REC,V,'raw_numeric_value','source_row_number','source_priority','LOS','Mortality','age_years','admissionheight','admissionweight','landmark_hours','SOFA_reference_rolling','SOFA_reference_first24h','reference_end_offset_minutes','end_offset_minutes','sofa_24hours'}
            types={c:'string' for c in columns if c not in numeric}
            yield from pd.read_csv(path,usecols=columns,dtype=types,chunksize=size,float_precision='round_trip')


    def read(path,cols,size):
        return pd.concat(list(batches(path,cols,size)),ignore_index=True)


    def bools(s):
        a=s.astype('string').str.lower()
        if not a.isin(['true','false']).all(): raise ValueError('Invalid Boolean flag')
        return a.eq('true').astype(bool)


    def numeric(s): return pd.to_numeric(s,errors='coerce').astype(float)


    def summary(x):
        a=np.asarray(x,dtype=float); a=a[np.isfinite(a)]
        if not len(a): return dict(n=0,minimum=np.nan,p01=np.nan,q1=np.nan,median=np.nan,q3=np.nan,p99=np.nan,maximum=np.nan,mean=np.nan,sd=np.nan,zero=0,negative=0)
        q=np.quantile(a,[.01,.25,.5,.75,.99]); return dict(n=len(a),minimum=float(a.min()),p01=q[0],q1=q[1],median=q[2],q3=q[3],p99=q[4],maximum=float(a.max()),mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else np.nan,zero=int((a==0).sum()),negative=int((a<0).sum()))


    def first(g,n):
        result=np.full(n,np.inf)
        if len(g): np.minimum.at(result,g['sid'].to_numpy(dtype=int),g[AV].to_numpy(dtype=float))
        return result


    def coverage_row(db,name,h,eligible,mask,**kw):
        count=int((eligible&mask).sum()); den=int(eligible.sum())
        return dict(database=db,feature_name=name,landmark_hours=h,eligible_patients=den,patients_available=count,coverage_pct=100*count/den if den else np.nan,**kw)


    def verify_batch(b,db,table,c,maps,ref03b):
        if not b.database.eq(db).all() or not b[SRC].eq(table).all(): raise ValueError('Wrong source label')
        for k in (ID,PID,MID,F,UNIT):
            if b[k].isna().any(): raise ValueError(f'Missing {k}')
            b[k]=b[k].astype('string')
        for k in (OBS,AV,REC,V,'raw_numeric_value','source_priority','source_row_number'): b[k]=numeric(b[k])
        pre=bools(b.p6_pre_icu_height)
        cut=b[ID].map(c._cutoff)
        obsok=b[OBS].ge(0)&~pre
        if db=='mimic' and table=='chartevents': obsok |= pre & b[F].eq('Height') & b[OBS].lt(0) & b[OBS].ge(b[ID].map(c._hospital_start))
        ok=(b[ID].map(c[PID]).eq(b[PID])&obsok&b[OBS].le(cut)&b[AV].le(cut)&b[AV].ge(b[OBS])&np.isfinite(b[AV])&np.isfinite(b[OBS])&np.isfinite(b[V])&np.isfinite(b.raw_numeric_value)&b.source_row_number.ge(0)&b.source_row_number.eq(b.source_row_number.round()))
        ok &= b[F].eq(b[MID].map(maps[F])) & b[UNIT].eq(b[MID].map(maps[UNIT])) & b.source_priority.eq(b[MID].map(maps.source_priority))
        expected=b.raw_numeric_value*b[MID].map(maps.conversion_scale)+b[MID].map(maps.conversion_offset)
        ok &= np.isclose(b[V],expected,rtol=1e-12,atol=1e-12)&ref03b.valid_value(b)
        # Native recorded clock must not be after the stated availability clock.
        basis=b.p6_availability_basis
        expected_clock=np.maximum(b[OBS],b[REC])
        ok &= ((basis.eq('recorded_clock') & b[REC].notna() & b[AV].eq(expected_clock)) |
               (basis.eq('observation_proxy') & b[REC].isna() & b[AV].eq(b[OBS]) & (db=='eicu' and table in ('vitalperiodic','vitalaperiodic'))))
        if not ok.fillna(False).all(): raise ValueError(f'{db}/{table}: {int((~ok.fillna(False)).sum())} invalid mapped events')
        b['sid']=b[ID].map(pd.Series(np.arange(len(c)),index=c.index)).astype('int32')
        b['specimen_id']=b.specimen_id.fillna('').astype('string'); b['quality_flag']=b.quality_flag.fillna('').astype('string')
        return b


    def duplicate_audit(g):
        # Exact same-value/time across sources is only a possible duplicate. Same
        # timestamp can contain distinct specimens or genuine repeat measurements.
        k=['sid',OBS,V]; x=g.groupby(k,sort=False,dropna=False).agg(n=(V,'size'),sources=(SRC,'nunique'),maps=(MID,'nunique'))
        multi=x.n.gt(1); cross=x.sources.gt(1); mapping=x.maps.gt(1)
        conflict=g.groupby(['sid',OBS],sort=False)[V].nunique().gt(1)
        return dict(exact_value_time_groups=int(multi.sum()),extra_rows_if_collapsed=int((x.loc[multi,'n']-1).sum()),cross_source_candidate_groups=int(cross.sum()),cross_mapping_candidate_groups=int(mapping.sum()),same_time_distinct_value_groups=int(conflict.sum()))


    def pair_first(groups,n,db,name,features):
        """Exact observation-time coavailability only; no nearest-time pairing.

    BP/GCS require same source; MIMIC labs require same nonempty specimen ID
    from labevents, as well as exact observation time. eICU lab time is a proxy,
    not verified sample identity. Positive denominators only for ratio checks.
    """
        keys=['sid',OBS,SRC]; lab=name not in ('PP_NIBP','PP_ART','GCS_components')
        if lab and db=='mimic': keys+=['specimen_id']
        pieces=[]
        for f in features:
            g=groups.get(f)
            if g is None or g.empty: return np.full(n,np.inf)
            g=g.copy()
            if lab:
                g=g[g[SRC].eq('labevents' if db=='mimic' else 'lab')]
                if db=='mimic': g=g[g.specimen_id.ne('')]
            if f=='GCS_V': g=g[g.quality_flag.ne('verbal_intubation_review')]
            if g.empty: return np.full(n,np.inf)
            # Conflicting same-key values are not silently resolved for pairing.
            z=g.groupby(keys,sort=False).agg(clock=(AV,'min'),distinct=(V,'nunique'),measurement=(V,'first')).reset_index()
            z=z[z.distinct.eq(1)]
            if f in ('Albumin','ALC_direct','Lymphocytes_pct') and name not in ('ALC_from_pct',): z=z[z.measurement.gt(0)]
            if f=='WBC': z=z[z.measurement.gt(0)]
            z=z.drop(columns='distinct').rename(columns={'clock':f+'_clock','measurement':f+'_value'})
            pieces.append(z)
        out=pieces[0]
        for z in pieces[1:]: out=out.merge(z,on=keys,how='inner',validate='one_to_one')
        if name.startswith('PP_'): out=out[out[features[0]+'_value'].ge(out[features[1]+'_value'])]
        out[AV]=out[[f+'_clock' for f in features]].max(axis=1)
        return first(out,n)


    def audit_db(db,a,c,maps,qc,sourceqc,elig,ref03b):
        c=c.set_index(ID); n=len(c); end=c._eligible_end.to_numpy(dtype=float); eligible={h:end>60*h for h in LANDMARKS}
        for h,e in eligible.items():
            wanted=elig.loc[(elig.database==db)&(elig.landmark_hours==h),'eligible_strict_observation_bound']
            if len(wanted)!=1 or int(wanted.iloc[0])!=int(e.sum()): raise ValueError(f'{db} eligibility mismatch at {h}')
        maps=maps[maps.database.eq(db)].set_index(MID); qc=qc[qc.database.eq(db)].set_index(MID)
        parts=[]; counts=[]; source_rows=[]
        for table,mt in maps.groupby(SRC):
            path=locate(a.input/db,table); seen={}; rows=0; rawkeys=[]
            for b in batches(path,COLS,a.chunksize):
                b=verify_batch(b,db,table,c,mt,ref03b)
                rows+=len(b)
                for k,v in b[MID].value_counts().items(): seen[k]=seen.get(k,0)+int(v)
                rawkeys.append(b[['source_row_number',MID]].copy())
                # Keep compact columns only. No raw clinical text in audit reports.
                keep=b[['sid',F,SRC,MID,'specimen_id','quality_flag',OBS,AV,V,'p6_availability_basis']].copy()
                for k in (F,SRC,MID,'specimen_id','quality_flag','p6_availability_basis'): keep[k]=keep[k].astype('category')
                parts.append(keep)
            if rawkeys and pd.concat(rawkeys,ignore_index=True).duplicated().any(): raise ValueError(f'{db}/{table}: duplicate source-row/mapping identity')
            expected=int(sourceqc.loc[(sourceqc.database==db)&(sourceqc.source_table==table),'accepted_events'].item())
            if rows!=expected: raise ValueError(f'{db}/{table}: accepted row count mismatch')
            for k in mt.index:
                actual=seen.get(k,0); exp=int(qc.at[k,'accepted'])
                if actual!=exp: raise ValueError(f'{db}/{table}: mapping {k} count mismatch')
                counts.append(dict(database=db,source_table=table,mapping_id=k,feature_name=mt.at[k,F],expected=exp,observed=actual))
            source_rows.append(dict(database=db,source_table=table,expected=expected,observed=rows,verified=True))
            print(f'{db}/{table}: {rows:,} verified',flush=True)
        # Convert categories to stable shared categories before concatenation.
        for col in (F,SRC,MID,'specimen_id','quality_flag','p6_availability_basis'):
            cats=pd.Index([])
            for p in parts: cats=cats.union(p[col].cat.categories,sort=False)
            for p in parts: p[col]=p[col].cat.set_categories(cats)
        data=pd.concat(parts,ignore_index=True); del parts
        # observed=True avoids generating a Cartesian product of categories.
        groups={str(f):g.copy() for f,g in data.groupby(F,observed=True,sort=False)}; del data
        dist=[]; cov=[]; dup=[]; avail=[]; earliest={}; rolls={}
        for f in sorted(maps[F].unique()):
            g=groups.get(f,pd.DataFrame(columns=['sid',OBS,AV,V,SRC,MID]))
            earliest[f]=first(g,n)
            dist.append(dict(database=db,feature_name=f,target_unit=maps.loc[maps[F].eq(f),UNIT].iloc[0],patients=int(g.sid.nunique()),**summary(g[V])))
            if len(g):
                # Remove unused categories on small feature groups before grouping.
                for k in (SRC,MID,'specimen_id','quality_flag','p6_availability_basis'): g[k]=g[k].cat.remove_unused_categories().astype('string')
                dup.append(dict(database=db,feature_name=f,**duplicate_audit(g)))
                for basis,count in g.p6_availability_basis.value_counts().items(): avail.append(dict(database=db,feature_name=f,availability_basis=basis,events=int(count)))
            for h,e in eligible.items(): cov.append(coverage_row(db,f,h,e,earliest[f]<=h*60,scope='event_only'))
            if f in {x for xs in SOFA_REQ.values() for x in xs}|{'NIBP_MAP','ART_MAP','GCS_E','GCS_M','GCS_V','GCS_total_direct'}:
                for h in LANDMARKS:
                    z=g[g[AV].le(h*60)&g[OBS].ge(max(0,h-24)*60)&g[OBS].le(h*60)]
                    flag=np.zeros(n,dtype=bool); flag[z.sid.to_numpy(dtype=int)]=True; rolls[f,h]=flag
        demo=read(locate(a.input/db,'demographics_raw'),[ID,PID,'age_years']+(['admissionheight','admissionweight'] if db=='eicu' else []),a.chunksize).set_index(ID)
        if demo.index.duplicated().any() or set(demo.index)!=set(c.index) or not demo.reindex(c.index)[PID].eq(c[PID]).all(): raise ValueError('Demographics ID mismatch')
        demo=demo.reindex(c.index); age=numeric(demo.age_years).between(18,120).to_numpy(); earliest['Age']=np.where(age,0,np.inf)
        baseline=[]
        for f,col,lo,hi in [('Height','admissionheight',100,250),('Weight','admissionweight',2,500)]:
            t=earliest.get(f,np.full(n,np.inf)).copy()
            if col in demo:
                flag=numeric(demo[col]).between(lo,hi).to_numpy(); t=np.minimum(t,np.where(flag,0,np.inf))
            earliest[f]=t
        for f in ('Age','Height','Weight'):
            for h,e in eligible.items(): baseline.append(coverage_row(db,f,h,e,earliest[f]<=h*60,scope='events_plus_assumed_admission_baseline'))
        def get(f): return earliest.get(f,np.full(n,np.inf))
        def both(*fs): return np.maximum.reduce([get(f) for f in fs])
        anc=np.minimum(get('ANC_direct'),both('WBC','Neutrophils_pct')); alc=np.minimum(get('ALC_direct'),both('WBC','Lymphocytes_pct'))
        joint={'ANC':anc,'ALC':alc,'NLR':np.maximum(anc,alc),'PLR':np.maximum(get('Platelets'),alc),'RAR':both('RDW','Albumin'),'BMI':both('Height','Weight'),'PP_NIBP':both('NIBP_SBP','NIBP_DBP'),'PP_ART':both('ART_SBP','ART_DBP'),'ePWV_NIBP':both('Age','NIBP_SBP','NIBP_DBP'),'ePWV_ART':both('Age','ART_SBP','ART_DBP'),'GCS':np.minimum(get('GCS_total_direct'),both('GCS_E','GCS_M','GCS_V'))}
        joint_rows=[coverage_row(db,f,h,e,t<=60*h,scope='component_coavailability_not_pairing') for f,t in joint.items() for h,e in eligible.items()]
        paired=[]
        for name,fs in PAIR_SPECS.items():
            t=pair_first(groups,n,db,name,fs); scope='same_source_same_time' if name in ('PP_NIBP','PP_ART','GCS_components') else 'same_specimen_and_time' if db=='mimic' else 'same_lab_time_proxy'
            for h,e in eligible.items(): paired.append(coverage_row(db,name,h,e,t<=60*h,scope=scope))
        for name in ('PP_NIBP','PP_ART'):
            t=np.maximum(pair_first(groups,n,db,name,PAIR_SPECS[name]),get('Age'))
            for h,e in eligible.items(): paired.append(coverage_row(db,name.replace('PP_','ePWV_'),h,e,t<=60*h,scope='same_source_same_time_plus_assumed_baseline_age'))
        sofa=[]
        for h,e in eligible.items():
            def roll(f): return rolls.get((f,h),np.zeros(n,dtype=bool))
            gcs=roll('GCS_total_direct')|(roll('GCS_E')&roll('GCS_M')&roll('GCS_V')); mp=roll('NIBP_MAP')|roll('ART_MAP')
            for component,fs in SOFA_REQ.items():
                flags=[gcs if f=='GCS_any' else mp if f=='MAP_any' else roll(f) for f in fs]
                for f,flag in zip(fs,flags): sofa.append(coverage_row(db,f,h,e,flag,organ=component,scope='rolling_component',lookback_hours=min(h,24)))
                sofa.append(coverage_row(db,'ALL_LISTED_COMPONENTS',h,e,np.logical_and.reduce(flags),organ=component,scope='rolling_joint_not_score',lookback_hours=min(h,24)))
        return {'source_qc':source_rows,'mapping_qc':counts,'feature_distribution':dist,'landmark_coverage':cov,'duplicate_candidates':dup,'availability_basis':avail,'baseline_coverage':baseline,'joint_availability':joint_rows,'pairing_candidates':paired,'sofa_component_coverage':sofa}


    def audit_reference(a,c,m):
        if not m.get('sofa_reference'): return []
        c=c.set_index(ID); p=locate(a.input/'mimic'/'sofa_reference','landmark_sofa_reference')
        fields=[ID,'landmark_hours','SOFA_reference_rolling','SOFA_reference_first24h','reference_end_offset_minutes','reference_only']
        d=read(p,fields,a.chunksize); d[ID]=d[ID].astype('string')
        if d.duplicated([ID,'landmark_hours']).any() or not bools(d.reference_only).all() or not d.landmark_hours.isin(LANDMARKS).all(): raise ValueError('Invalid SOFA reference keys')
        if len(d)!=m['sofa_reference']['landmark_rows']: raise ValueError('SOFA reference row count mismatch')
        rows=[]; base24=None
        expected=pd.read_csv(a.input/'03b_sofa_reference_coverage.csv').set_index('landmark_hours')
        for h in LANDMARKS:
            z=d[d.landmark_hours.eq(h)].set_index(ID); ids=c.index[c._eligible_end.gt(h*60)]
            if set(z.index)!=set(ids): raise ValueError(f'SOFA reference eligibility mismatch {h}')
            clock=numeric(z.reference_end_offset_minutes); roll=numeric(z.SOFA_reference_rolling); base=numeric(z.SOFA_reference_first24h)
            if (roll.notna() & clock.isna()).any() or not (clock.dropna().le(h*60)&clock.dropna().gt(h*60-60)).all(): raise ValueError('Invalid reference time')
            if h<24 and base.notna().any(): raise ValueError('Premature first24h SOFA')
            if h==24:
                base24=base.copy()
                if not np.allclose(base,roll,equal_nan=True): raise ValueError('First24h reference mismatch')
            if h>24 and not np.allclose(base,base24.reindex(z.index),equal_nan=True): raise ValueError('First24h carry-forward mismatch')
            for name,x,col in [('rolling',roll,'rolling_reference_nonmissing'),('first24h',base,'first24h_reference_nonmissing')]:
                if not x.dropna().between(0,24).all() or not x.dropna().eq(x.dropna().round()).all(): raise ValueError('Invalid SOFA value')
                if int(x.notna().sum())!=int(expected.at[h,col]): raise ValueError('SOFA reference count mismatch')
                rows.append(dict(database='mimic',landmark_hours=h,reference=name,eligible_patients=len(z),reference_only=True,**summary(x)))
        return rows



    def run(a, ref, ref03b, comm, rank, size):
        setup=None; stage=None
        if rank==0:
            try:
                if a.output.exists(): raise FileExistsError(a.output)
                m=read_json(a.input/'03b_manifest.json'); m2=read_json(a.events/'02_manifest.json'); ma=read_json(a.audit/'02a_manifest.json'); md=read_json(a.dictionary/'03a_manifest.json')
                if not all(x['complete'] for x in (m,m2,ma,md)) or m['landmarks_hours']!=LANDMARKS or ma['landmarks_hours']!=LANDMARKS or md['landmarks_hours']!=LANDMARKS or m2['horizon_hours']!=48: raise ValueError('Invalid upstream manifests')
                for path,key in [(a.events/'02_manifest.json','stage02_manifest_sha256'),(a.audit/'02a_manifest.json','stage02a_manifest_sha256'),(a.dictionary/'03a_manifest.json','stage03a_manifest_sha256'),(a.dictionary/'03a_feature_dictionary.csv','dictionary_sha256'),(a.harmonize_script,'script_sha256')]:
                    if sha(path)!=m[key]: raise ValueError(f'Provenance mismatch: {path}')
                if sha(a.extract_script)!=m2['script_sha256'] or sha(a.audit/'02a_landmark_eligibility.csv')!=md['input_sha256']['02a_landmark_eligibility.csv']: raise ValueError('Extraction script or eligibility hash mismatch')
                _,expected_maps=ref03b.load_mappings(a.dictionary/'03a_feature_dictionary.csv',m['provisional'])
                maps=pd.read_csv(a.input/'03b_applied_mappings.csv',dtype=str,keep_default_na=False)
                keys=[MID,'database',SRC,F,UNIT,'conversion_scale','conversion_offset','source_priority']
                for k in keys[-3:]: maps[k]=pd.to_numeric(maps[k],errors='raise')
                pd.testing.assert_frame_equal(maps[keys].sort_values(MID).reset_index(drop=True),expected_maps[keys].sort_values(MID).reset_index(drop=True),check_dtype=False)
                qc=pd.read_csv(a.input/'03b_mapping_qc.csv'); sq=pd.read_csv(a.input/'03b_source_qc.csv'); elig=pd.read_csv(a.audit/'02a_landmark_eligibility.csv')
                if len(maps)!=m['applied_mappings'] or qc.mapping_id.duplicated().any() or set(qc.mapping_id)!=set(maps.mapping_id) or int(qc.accepted.sum())!=m['accepted_events'] or int(sq.accepted_events.sum())!=m['accepted_events']: raise ValueError('Invalid mapping/source totals')
                a.output.parent.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.03c_',dir=a.output.parent))
                # Reuse the exact stage 03b cohort reconstruction in a temporary directory.
                # It reads only small admission/patient metadata, not raw event tables.
                with tempfile.TemporaryDirectory(dir=stage) as tmp:
                    tmp=Path(tmp); [ (tmp/db).mkdir() for db in DBS ]
                    from types import SimpleNamespace
                    args=SimpleNamespace(input=a.events,cohorts=a.cohorts,mimic_root=a.mimic_root,eicu_root=a.eicu_root,chunksize=a.chunksize)
                    cohorts,_=ref03b.prepare_cohorts(ref,args,m2,tmp)
                # Confirm the copied outcomes and baseline files have not changed.
                for db in DBS:
                    for name in ('outcomes','demographics_raw'):
                        if sha(locate(a.input/db,name))!=sha(locate(a.events/db,name)): raise ValueError(f'{db}/{name} mismatch')
                setup=(None,stage,m,maps,qc,sq,elig,cohorts)
            except Exception:
                if stage: shutil.rmtree(stage,ignore_errors=True)
                setup=(traceback.format_exc(),None,None,None,None,None,None,None)
        if comm: setup=comm.bcast(setup,root=0)
        error,stage,m,maps,qc,sq,elig,cohorts=setup
        if error: raise RuntimeError(error)
        reports=[]; errors=[]
        for i,db in enumerate(DBS):
            if i%size!=rank: continue
            try:
                r=audit_db(db,a,cohorts[db],maps,qc,sq,elig,ref03b)
                if db=='mimic': r['sofa_reference_distribution']=audit_reference(a,cohorts[db],m)
                reports.append(r)
            except Exception: errors.append(f'{db}: {traceback.format_exc()}')
        gathered=comm.gather((reports,errors),root=0) if comm else [(reports,errors)]; error=None
        if rank==0:
            try:
                failures=[e for _,es in gathered for e in es]
                if failures: raise RuntimeError('\n'.join(failures))
                allrows={}
                for rs,_ in gathered:
                    for r in rs:
                        for k,v in r.items(): allrows.setdefault(k,[]).extend(v)
                if sum(r['observed'] for r in allrows['source_qc'])!=m['accepted_events']: raise ValueError('Final accepted event count mismatch')
                # Common concepts are based on the applied dictionary, not chosen
                # from external-test outcomes or an arbitrary missingness threshold.
                cov=pd.DataFrame(allrows['landmark_coverage'])
                common=cov.pivot(index=['feature_name','landmark_hours'],columns='database',values=['patients_available','eligible_patients','coverage_pct'])
                common.columns=['_'.join(x) for x in common.columns]; common=common.reset_index()
                common['mapped_in_both']=common['eligible_patients_mimic'].notna() & common['eligible_patients_eicu'].notna()
                allrows['cross_database_coverage']=common.to_dict('records')
                for k,v in allrows.items(): pd.DataFrame(v).to_csv(stage/f'03c_{k}.csv',index=False)
                meta=dict(complete=True,stage='03c',script_sha256=sha(Path(__file__)),stage03b_manifest_sha256=sha(a.input/'03b_manifest.json'),stage02a_manifest_sha256=sha(a.audit/'02a_manifest.json'),input_report_sha256={k:sha(a.input/k) for k in ('03b_applied_mappings.csv','03b_mapping_qc.csv','03b_source_qc.csv')},mpi_ranks=size,landmarks_hours=LANDMARKS,accepted_events=m['accepted_events'],output_rows={k:len(v) for k,v in allrows.items()},notes=['All mappings remain provisional; no event modification, imputation, score computation or final feature selection.','Coverage denominator is strict observation eligibility from stage 02a. Event coverage uses availability clock, not measurement clock alone.','Baseline admission height/weight and age assumed available at admission, not independently timestamp verified.','Exact same-value/time groups are candidates only; no deletion. Pairing is conservative exact-time diagnostic; MIMIC lab requires specimen identity, eICU time is proxy. No nearest-neighbor pairing.','SOFA component coverage is a diagnostic rolling window, not a score; intervention and respiratory sources not yet harmonized, missing is not normal.','Reference SOFA is retrospective and never a predictor here.','Distributions describe retained values, not clinical validation; no patient-level exports.'])
                (stage/'03c_manifest.json').write_text(json.dumps(meta,indent=2)); stage.rename(a.output); print('Completed:',a.output,flush=True)
            except Exception:
                error=traceback.format_exc(); shutil.rmtree(stage,ignore_errors=True)
        if comm: error=comm.bcast(error,root=0)
        if error: raise RuntimeError(error)

    return SimpleNamespace(**{k: v for k, v in locals().items() if not k.startswith("_")})


# ===== 03d: finalize_harmonized_events =====

def _stage03d_namespace():
    DBS=('mimic','eicu'); HOURS=list(range(3,49,3))
    ID='p6_stay_id'; PID='p6_patient_id'; OBS='p6_event_offset_minutes'
    AV='p6_available_offset_minutes'; REC='p6_recorded_offset_minutes'
    END='valid_until_minutes'; F='feature_name'; SRC='source_table'; MID='mapping_id'; V='value'
    # Broad technical screening proposals, NOT reference intervals. Outliers outside
    # these ranges are counted and retained in restricted rejected-event files.
    # Bounds are intentionally broad and need clinical review before publication.
    RANGES={'WBC':(0,500),'RBC':(0,15),'Hemoglobin':(0,30),'Hematocrit':(0,100),
     'Platelets':(0,3000),'ANC_direct':(0,500),'ALC_direct':(0,500),
     'RDW':(0,100),'RDW_SD':(0,200),'Albumin':(0,10),'Creatinine':(0,50),
     'BUN':(0,500),'Bilirubin_Total':(0,100),'Bilirubin_Direct':(0,100),
     'Glucose':(0,2000),'Glucose_Fingerstick':(0,2000),'Sodium':(50,250),
     'Potassium':(0,25),'Chloride':(0,250),'Calcium_Total':(0,30),
     'Calcium_Ionized':(0,5),'Magnesium':(0,30),'Phosphate':(0,50),
     'Bicarbonate':(0,100),'Lactate':(0,50),'INR':(0,50),'PT':(0,500),'PTT':(0,500),
     'MCV':(20,250),'MCH':(0,100),'MCHC':(0,100),'CVP':(-30,60),'ICP':(-30,150),
     'PA_SBP':(0,200),'PA_DBP':(0,150),'PA_MAP':(0,150),'CPP':(-50,250),
     'FiO2':(20,100),'pO2_blood':(0,800),'pCO2_blood':(0,300),'pH_blood':(6,8.5),
     'Base_Excess':(-50,50),'O2_Flow':(0,100),'PEEP_set':(0,60),
     'Tidal_Volume_set':(0,3000),'Tidal_Volume_observed':(0,3000),
     'Tidal_Volume_spontaneous':(0,3000),'Mean_Airway_Pressure':(0,100),
     'Peak_Inspiratory_Pressure':(0,150),'Plateau_Pressure':(0,100),
     'Minute_Ventilation':(0,100),'Ventilator_Rate_set':(0,120),
     'Respiratory_Rate_total':(0,120)}
    # Exact IDs + explicit units. Blank units allowed only for two documented
    # device-specific item IDs (no general unit imputation).
    M_CHART={'225664':('Glucose_Fingerstick','mg/dL',{'' ,'mg/dL'}),
     '223835':('FiO2','%',{'','%'}),'225677':('Phosphate','mg/dL',{'mg/dL'}),
     '225625':('Calcium_Total','mg/dL',{'mg/dL'}),'227465':('PT','s',{'sec'}),
     '227466':('PTT','s',{'sec'}),'227467':('INR','ratio',{''}),
     '220765':('ICP','mmHg',{'mmHg'}),'224684':('Tidal_Volume_set','mL',{'mL'}),
     '224686':('Tidal_Volume_spontaneous','mL',{'mL'})}
    M_LAB={'50802':('Base_Excess','mmol/L',{'mEq/L'}),'50818':('pCO2_blood','mmHg',{'mm Hg'}),
     '50820':('pH_blood','ratio',{'units'}),'50821':('pO2_blood','mmHg',{'mm Hg'}),
     '50905':('LDL','mg/dL',{'mg/dL'}),'50816':('FiO2','%',{'%'})}
    RESP={'O2_Flow','FiO2','Respiratory_Rate_total','PEEP_set','Ventilator_Rate_set',
     'Plateau_Pressure','Tidal_Volume_set','Peak_Inspiratory_Pressure','Mean_Airway_Pressure','Minute_Ventilation'}
    REF_BG='https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/measurement/bg.sql'


    def j(path): return json.loads(path.read_text())
    def csv(path): return pd.read_csv(path,dtype=str,keep_default_na=False)
    def check(ok,msg):
        if not ok: raise ValueError(msg)

    def common(m):
        return set(m.loc[m.database.eq('mimic'),F]) & set(m.loc[m.database.eq('eicu'),F])

    def supplements(d, dictionaries=None):
        """Explicit, inventory-bound additions. No fuzzy matches or blank-unit guessing."""
        rows=[]
        for r in d.itertuples(index=False):
            if r.decision=='proposed_exact' or int(r.events_by_cutoff)==0: continue
            spec=None; reason=''
            if r.database=='mimic' and r.value_field=='valuenum':
                table=M_CHART if r.source_table=='chartevents' else M_LAB if r.source_table=='labevents' else {}
                q=table.get(r.itemid_or_type)
                if q and r.unit in q[2]:
                    spec=q[:2]; reason='Explicit MIMIC item ID and unit; clinical review required'
                    if dictionaries is not None:
                        dd=dictionaries['d_labitems' if r.source_table=='labevents' else 'd_items']
                        check(dd.loc[r.itemid_or_type,'label']==r.label,'MIMIC dictionary label mismatch')
                        if r.source_table=='labevents': check(dd.loc[r.itemid_or_type,'fluid'].lower()=='blood','Nonblood lab')
            elif r.database=='eicu' and r.source_table=='lab' and r.value_field=='labresult':
                u=r.unit.lower().strip(); iu=r.label_context.removeprefix('interface_unit=').lower().strip()
                if r.label=='-polys' and r.itemid_or_type=='3' and u=='%' and iu=='%':
                    spec=('Neutrophils_pct','%'); reason='Polymorphonuclear differential percent; proxy for neutrophils, excludes separate bands; review'
                elif r.label=='LDL' and u==iu=='mg/dl': spec=('LDL','mg/dL'); reason='Explicit compatible units'
                elif r.label in ('paO2','paCO2') and r.itemid_or_type=='7' and u.replace(' ','')=='mmhg' and iu.replace(' ','').replace('/','').replace('(','').replace(')','')=='mmhg':
                    spec=('pO2_blood' if r.label=='paO2' else 'pCO2_blood','mmHg'); reason='Explicit arterial label; compatible pressure units'
                elif r.label=='pH' and r.itemid_or_type=='7' and u in ('','units','unit','unit(s)') and iu in ('','unit','units','unit(s)','ph units'):
                    spec=('pH_blood','ratio'); reason='Dimensionless pH, blood gas lab type'
                elif r.label=='Base Excess' and r.itemid_or_type=='7' and u=='meq/l' and iu in ('','meq/l','mmol/l','mm/l'):
                    spec=('Base_Excess','mmol/L'); reason='Monovalent acid-base equivalent; explicit system unit'
                elif r.label=='FiO2' and r.itemid_or_type=='7' and u=='%' and iu in ('','%'):
                    spec=('FiO2','%'); reason='Explicit percent; reject ambiguous interface units'
            elif r.database=='eicu' and r.source_table=='nursecharting' and r.value_field=='nursingchartvalue' and r.label=='Value' and r.unit=='':
                other={'Score (Glasgow Coma Scale)':'GCS_total_direct','Eye Opening':'GCS_E','Best Eye Response':'GCS_E','Motor Response':'GCS_M','Best Motor Response':'GCS_M','Verbal Response':'GCS_V','Best Verbal Response':'GCS_V','RASS':'RASS'}
                context=r.label_context.removesuffix(' | Other Vital Signs and Infusions')
                if context in other and r.label_context.endswith(' | Other Vital Signs and Infusions'):
                    spec=(other[context],'score'); reason='Exact named score context; integer validity checked; intubation/sedation review pending'
            elif r.database=='eicu' and r.source_table=='respiratorycharting' and r.decision=='review_rule' and r.feature_name in RESP and r.value_field=='respchartvalue' and r.label_context in ('respFlowSettings','respFlowPtVentData'):
                spec=(r.feature_name,r.target_unit); reason='Exact respiratory flow-sheet context; native unit inferred from named parameter, provisional'
            if spec:
                x=r._asdict(); x.update(feature_name=spec[0],target_unit=spec[1],conversion_scale=1.,conversion_offset=0.,source_priority=1 if r.source_table in ('lab','labevents') else 2,decision='supplemental_proposal',approval_status='pending',reason=reason)
                x['clinical_category']=r.clinical_category or ('neurology' if spec[0] in ('ICP','RASS','GCS_total_direct','GCS_E','GCS_M','GCS_V') else 'respiratory' if spec[0] in RESP or spec[0].endswith('_blood') or spec[0].startswith('Tidal_Volume') else 'chemistry')
                x['native_unit']=r.unit or spec[1]; x['source_unit_basis']='explicit_reviewed_context' if not r.unit else 'source_unit'; x['conversion_rule']='identity; MIMIC FiO2 special rule applied separately' if spec[0]=='FiO2' else 'identity'; x['feature_type']='numeric'; x['aggregation']='score_specific_review' if spec[1]=='score' else 'min,median,mean,max'
                rows.append(x)
        out=pd.DataFrame(rows,columns=d.columns)
        check(not out[MID].duplicated().any(),'Duplicate supplements')
        return out

    def screening(g):
        """Retain broad plausible values, never winsorize; preserve rejected rows."""
        x=g[V].astype(float); reason=pd.Series('',index=g.index,dtype='string')
        reason.loc[~np.isfinite(x)]='nonfinite'
        # Known sentinel pattern seen in the actual 03c audit, limited to lab counts.
        lab=g[F].isin(['WBC','Hemoglobin','Hematocrit','INR','PT','PTT'])
        reason.loc[lab & g.raw_numeric_value.eq(999999)]='sentinel_999999'
        for f,(lo,hi) in RANGES.items():
            m=g[F].eq(f)&~x.between(lo,hi)&reason.eq(''); reason.loc[m]='provisional_range'
        return reason

    def normalize_fio2(g,maps):
        # Explicit exception from MIT-LCP bg.sql for these two documented MIMIC IDs.
        allowed=set(maps.loc[maps.database.eq('mimic') & maps.itemid_or_type.isin(['223835','50816']),MID])
        m=g[MID].isin(allowed)&g[F].eq('FiO2')&g[V].gt(.2)&g[V].le(1.)
        g.loc[m,V]*=100
        g.loc[m,'quality_flag']='fio2_fraction_to_percent_mimic'
        return int(m.sum())

    def versions(g,db,lab_features):
        """Version lower-priority copies, never use a future value early.

    MIMIC lab preference applies to matching time/concept only when at most
    one distinct known blood specimen is represented and lab values agree.
    Conflicting specimens/lab results are retained and explicitly flagged.
    eICU conservative exact-value cross-source policy; disagreements retained.
    No blind removal of independent samples or same-source observations.
    """
        g=g.copy(); g[END]=np.nan; g['dedup_status']='independent'
        keys=[ID,F,OBS]; counts={'superseded':0,'same_value':0,'conflicting_value':0,'ambiguous_rows':0,'never_active':0}
        if db=='mimic':
            labs=g[g[SRC].eq('labevents')&g[F].isin(lab_features)]
            chart=g[g[SRC].eq('chartevents')&g[F].isin(lab_features)]
            if not labs.empty and not chart.empty:
                l=labs.groupby(keys,sort=False).agg(preferred_av=(AV,'min'),preferred_value=(V,'first'),value_n=(V,'nunique'),specimen_n=('specimen_id','nunique'),specimen_known=('specimen_id',lambda s:s.fillna('').ne('').all())).reset_index()
                q=chart.reset_index(names='idx').merge(l,on=keys,how='inner',validate='many_to_one')
                ok=q.value_n.eq(1)&q.specimen_n.eq(1)&q.specimen_known
                good=q[ok]; bad=q[~ok]; idx=good.idx.to_numpy()
                g.loc[idx,END]=good.preferred_av.to_numpy(); g.loc[idx,'dedup_status']='superseded_by_labevents'
                g.loc[bad.idx,'dedup_status']='ambiguous_lab_overlap'
                counts.update(superseded=len(good),same_value=int(good[V].eq(good.preferred_value).sum()),conflicting_value=int(good[V].ne(good.preferred_value).sum()),ambiguous_rows=len(bad))
        else:
            preferred={'NIBP_SBP':'vitalaperiodic','NIBP_DBP':'vitalaperiodic','NIBP_MAP':'vitalaperiodic',
                       'Heart_Rate':'vitalperiodic','Respiratory_Rate':'vitalperiodic','SpO2':'vitalperiodic','Temperature':'vitalperiodic',
                       'ART_SBP':'vitalperiodic','ART_DBP':'vitalperiodic','ART_MAP':'vitalperiodic'}
            k=keys+[V]; pr=g[F].map(preferred)
            high=g[g[SRC].eq(pr)]; low=g[g[SRC].eq('nursecharting')&pr.notna()]
            if not high.empty and not low.empty:
                h=high.groupby(k,sort=False)[AV].min().rename('preferred_av').reset_index()
                q=low.reset_index(names='idx').merge(h,on=k,how='inner',validate='many_to_one')
                g.loc[q.idx,END]=q.preferred_av.to_numpy(); g.loc[q.idx,'dedup_status']='superseded_exact_cross_source'
                counts.update(superseded=len(q),same_value=len(q))
        # A repeated value for the same documented lab specimen, same feature and
        # time can be collapsed safely. Different specimen IDs and differing
        # values are never merged by this rule. Keep the first available value.
        if db=='mimic':
            same=g[g[SRC].eq('labevents') & g.specimen_id.fillna('').ne('')].sort_values(AV,kind='stable')
            repeated=same.duplicated([ID,F,OBS,'specimen_id',V],keep='first')
            idx=same.index[repeated]
            g.loc[idx,END]=g.loc[idx,AV]; g.loc[idx,'dedup_status']='repeated_same_specimen_value'
            counts['same_specimen_duplicates']=len(idx)
        else:
            counts['same_specimen_duplicates']=0
        # Same native record and mapping, identical measurement, repeated export
        # (nonblank native record ID required). Keep the earliest available copy.
        r=g[g.source_record_id.fillna('').ne('')].sort_values(AV,kind='stable')
        k=[ID,SRC,'source_record_id',MID,OBS,V,'specimen_id']
        dup=r.duplicated(k,keep='first'); idx=r.index[dup & r.dedup_status.ne('repeated_same_specimen_value')]
        g.loc[idx,END]=g.loc[idx,AV]; g.loc[idx,'dedup_status']='repeated_native_record'
        counts['native_record_duplicates']=len(idx)
        counts['never_active']=int((g[END].notna()&g[END].le(g[AV])).sum())
        return g,counts

    def active(g,t):
        return g[AV].le(t)&g[OBS].le(t)&(g[END].isna()|g[END].gt(t))

    def arterial_tags(ref,audit,a,g):
        """Use explicit specimen type, with its own availability. No PaO2 inference."""
        g['arterial_confirmed_available_minutes']=np.nan
        m=g[F].isin(['pO2_blood','pCO2_blood'])
        if not m.any(): return
        if g.database.iloc[0]=='eicu':
            g.loc[m,'arterial_confirmed_available_minutes']=g.loc[m,AV]; return
        path=ref.locate(a.events/'mimic','labevents'); parts=[]
        names=[ID,'itemid','specimen_id','value',AV]
        for b in audit.event_batches(ref,path,a.chunksize,names):
            b=b[b.itemid.isin(['52033','50800']) & b.specimen_id.fillna('').ne('') & b.value.notna()]
            if len(b): parts.append(b[[ID,'specimen_id','value',AV]])
        if not parts:return
        b=pd.concat(parts,ignore_index=True); b['art']=b.value.str.strip().str.upper().isin(['ART.','ART','ARTERIAL'])
        k=[ID,'specimen_id']; q=b.groupby(k).agg(all_arterial=('art','all'),tag_av=(AV,'min')).reset_index(); q=q[q.all_arterial]
        p=g[m & g.specimen_id.fillna('').ne('')].reset_index(names='idx').merge(q,on=k,how='inner',validate='many_to_one')
        g.loc[p.idx,'arterial_confirmed_available_minutes']=np.maximum(p[AV],p.tag_av).to_numpy()

    def standardize_candidate(b,db,t):
        """Normalize only explicit units, without making a timing/administration claim."""
        b=b.copy(); b['candidate_feature']=pd.Series('',index=b.index,dtype='string'); b['candidate_unit']=pd.Series('',index=b.index,dtype='string'); b['candidate_value']=np.nan
        def num(col): return pd.to_numeric(b[col],errors='coerce').astype(float)
        if db=='mimic' and t=='inputevents':
            drugs={'221906':'Norepinephrine','221289':'Epinephrine','221662':'Dopamine','221653':'Dobutamine'}
            b['candidate_feature']=b.itemid.map(drugs).astype('string')+'_rate'; v=num('rate'); ok=b.rateuom.str.lower().eq('mcg/kg/min')&v.ge(0)&np.isfinite(v)
            b.loc[ok,'candidate_value']=v[ok]; b.loc[ok,'candidate_unit']='mcg/kg/min'
        elif db=='eicu' and t=='infusiondrug':
            drug=b.drugname.str.extract(r'(?i)\b(norepinephrine|epinephrine|dopamine|dobutamine)\b',expand=False).str.lower().str.capitalize()
            b['candidate_feature']=drug.astype('string')+'_rate'; v=num('drugrate'); unit=b.drugname.str.extract(r'\(([^()]*)\)\s*$',expand=False).str.lower().str.strip()
            ok=unit.isin(['mcg/kg/min','mg/kg/min'])&v.ge(0)&np.isfinite(v); b.loc[ok,'candidate_value']=v[ok]*np.where(unit[ok].eq('mg/kg/min'),1000.,1.); b.loc[ok,'candidate_unit']='mcg/kg/min'
            # Do not infer patient weight, concentration, or availability from absent fields.
        elif db=='mimic' and t=='outputevents':
            b['candidate_feature']='Urine_volume_candidate'; v=num('value'); ok=b.valueuom.str.lower().eq('ml')&np.isfinite(v)&v.ge(0)
            # Irrigant in/out are separate candidates, not ordinary urine volumes.
            b.loc[b.itemid.isin(['227488','227489']),'candidate_feature']='GU_irrigant_candidate'
            b.loc[ok,'candidate_value']=v[ok]; b.loc[ok,'candidate_unit']='mL'
        elif db=='eicu' and t=='intakeoutput':
            labels={'urine','urine catheter','urine output (ml)-urethral catheter','urine output-foley','urine, void:','sn urine output(ml)'}
            ok=b.celllabel.str.strip().str.lower().isin(labels)&b.cellpath.str.contains('|Output (ml)|',regex=False,na=False); v=num('cellvaluenumeric'); ok &= v.ge(0)&np.isfinite(v)
            b.loc[ok,'candidate_feature']='Urine_volume_candidate'; b.loc[ok,'candidate_value']=v[ok]; b.loc[ok,'candidate_unit']='mL'
        for name in ('candidate_feature','candidate_unit'): b[name]=b[name].astype('string')
        b['candidate_value']=b.candidate_value.astype(float)
        return b

    def candidates(ref,audit,a,stage,db):
        """Extract source-native restricted candidates, NOT harmonized predictor values.
    Retain interval ends solely for subsequent causal review; never use totals
    or unknown-clock rows as predictors. No clinical free text in QC reports.
    """
        tasks={'mimic':['inputevents','outputevents','procedureevents'], 'eicu':['infusiondrug','intakeoutput','respiratorycare','respiratorycharting']}[db]
        target=stage/db/'intervention_candidates'; target.mkdir(); qc=[]
        for t in tasks:
            for quarantine in (False,True):
                name=t+('_not_ready' if quarantine else ''); path=ref.locate(a.events/db,name)
                hdr=ref.header(path); sink=ref.Sink(target/(name+('.parquet' if a.format=='parquet' else '.csv.gz')),a.format); n=0; numeric_candidates=0
                try:
                    for b in audit.event_batches(ref,path,a.chunksize,list(hdr)):
                        if db=='mimic':
                            ids={'inputevents':{'221906','221289','221662','221653'},'outputevents':{'226559','226560','226561','226584','226563','226564','226565','226567','226557','226558','227488','227489'},'procedureevents':{'225792','225794'}}[t]; b=b[b.itemid.isin(ids)].copy()
                        elif t=='infusiondrug': b=b[b.drugname.fillna('').str.contains(r'\b(?:norepinephrine|epinephrine|dopamine|dobutamine)\b',case=False,regex=True)].copy()
                        elif t=='intakeoutput': b=b[b.celllabel.fillna('').str.contains('urine',case=False,regex=False)].copy()
                        elif t=='respiratorycharting': b=b[b.respchartvaluelabel.fillna('').str.contains(r'ventilat|airway|intubat|extubat|oxygen delivery|mode',case=False,regex=True)].copy()
                        # No filtering of respiratoryCare: status, starts, ends must be reviewed together.
                        b=standardize_candidate(b,db,t); n+=len(b); numeric_candidates+=int(b.candidate_value.notna().sum())
                        if len(b) or not sink.started: sink.write(b)
                finally: sink.close()
                if not sink.started:
                    # A zero-row Parquet may yield no batches; emit an explicit empty file.
                    clocks={OBS,AV,REC,'p6_interval_end_offset_minutes'}
                    empty=pd.DataFrame({c:pd.Series(dtype='float64' if c in clocks else 'string') for c in hdr})
                    ref.save(standardize_candidate(empty,db,t),target/name,a.format)
                qc.append(dict(database=db,source_table=t,partition='not_ready' if quarantine else 'ready',candidate_rows=n,explicit_unit_numeric_candidates=numeric_candidates,predictor_eligible=False))
        return qc

    def baseline(ref,a,outdir,db):
        b=ref.small(ref.locate(a.input/db,'demographics_raw'),a.chunksize)
        check(b['stroke_type'].isin(('ischemic','hemorrhagic','mixed')).all(),'Invalid baseline stroke_type')
        r=b[[PID,ID,'stroke_type']].copy(); age=pd.to_numeric(b.age_years,errors='coerce'); r['Age']=age.where(age.ge(0)).clip(upper=90)
        # Top-code 90+ symmetrically; raw ages preserved in demographics_raw.
        gender=b.gender.str.strip().str.lower(); r['Gender']=gender.map({'m':'Male','male':'Male','f':'Female','female':'Female'}).astype('string')
        eth=b['race' if db=='mimic' else 'ethnicity'].str.strip().str.upper()
        r['Ethnicity']=pd.Series(pd.NA,index=b.index,dtype='string')
        for pat,label in [(r'^WHITE(?:$|[ -])|^CAUCASIAN$','White'),(r'^BLACK(?:$|[ -])|^AFRICAN AMERICAN$','Black'),(r'^HISPANIC(?:$|[ /-])|^LATINO(?:$|[ /-])','Hispanic'),(r'^ASIAN(?:$|[ -])','Asian'),(r'^AMERICAN INDIAN|^NATIVE AMERICAN','Native American'),(r'^OTHER$|^MULTIPLE RACE|^MULTIRACIAL','Other')]:
            r.loc[eth.str.contains(pat,regex=True,na=False),'Ethnicity']=label
        r['Height_admission_cm']=np.nan; r['Weight_admission_kg']=np.nan
        if db=='eicu':
            h=pd.to_numeric(b.admissionheight,errors='coerce'); w=pd.to_numeric(b.admissionweight,errors='coerce'); r['Height_admission_cm']=h.where(h.between(100,250)); r['Weight_admission_kg']=w.where(w.between(2,500))
        r['baseline_availability_basis']='admission_assumed_not_timestamp_verified'
        path=ref.save(r,outdir/'baseline_candidates',a.format)
        written=ref.small(path,a.chunksize,[PID,ID,'stroke_type']).set_index(ID).sort_index()
        expected=r[[PID,ID,'stroke_type']].astype('string').set_index(ID).sort_index()
        check(written.equals(expected),'Written baseline stroke_type mismatch: '+db)
        return [dict(database=db,feature_name=f,patients=len(r),nonmissing=int(r[f].notna().sum())) for f in ('Age','Gender','Ethnicity','Height_admission_cm','Weight_admission_kg')]

    def run_db(ref,harm,audit,old,a,stage,db,cohort,maps,extra,dictionaries,expected,qc):
        print(f'{db}: loading harmonized point events',flush=True)
        parts=[]; reports=[]; outdir=stage/db; outdir.mkdir()
        for s in sorted(maps.loc[maps.database.eq(db),SRC].unique()):
            path=ref.locate(a.input/db,s); b=old.read(path,harm.COLS,a.chunksize)
            exp=qc[qc.database.eq(db)&qc.source_table.eq(s)].set_index(MID).accepted
            got=b.groupby(MID).size().reindex(exp.index,fill_value=0)
            check(got.eq(exp).all() and len(b)==int(exp.sum()),f'{db}/{s}: 03b mapping counts disagree')
            parts.append(b)
        # Reuse 03b's exact same inventory key and native-clock parser on raw 02.
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            tmp=Path(tmp); (tmp/db).mkdir(); aa=SimpleNamespace(input=a.events,chunksize=a.chunksize,format=a.format)
            for s in sorted(extra.loc[extra.database.eq(db),SRC].unique()):
                e=extra[extra.database.eq(db)&extra[SRC].eq(s)]
                e=e.copy(); e[['conversion_scale','conversion_offset','source_priority']]=e[['conversion_scale','conversion_offset','source_priority']].apply(pd.to_numeric)
                _,rep=harm.process_source(ref,audit,aa,tmp,db,s,e,cohort,dictionaries.get('d_labitems' if s=='labevents' else 'd_items',{}),expected[db,s])
                for r in rep: check(r['matched_nonmissing']==int(e.set_index(MID).loc[r[MID],'events_by_cutoff']),'Supplement inventory mismatch: '+r[MID])
                reports.extend(rep); parts.append(old.read(ref.locate(tmp/db,s),harm.COLS,a.chunksize))
        g=pd.concat(parts,ignore_index=True); del parts
        # Validate clocks and cohort membership a second time before any modification.
        c=cohort.set_index(ID); cut=g[ID].map(c._cutoff)
        ok=g[ID].map(c[PID]).eq(g[PID])&g[AV].ge(g[OBS])&g[AV].le(cut)&g[OBS].le(cut)
        ok &= g[OBS].ge(0)|(g[F].eq('Height')&g.p6_pre_icu_height.astype('string').str.lower().eq('true'))
        check(ok.fillna(False).all(),db+': clock/cohort violation')
        allmaps=pd.concat([maps,extra],ignore_index=True); n_fio=normalize_fio2(g,allmaps)
        reason=screening(g); rejected=g[reason.ne('')].copy(); rejected['rejection_reason']=reason[reason.ne('')]
        rejected_q=rejected.groupby([F,'rejection_reason']).size().rename('rows').reset_index(); rejected_q['database']=db
        ref.save(rejected,outdir/'screening_rejected',a.format); g=g[reason.eq('')].reset_index(drop=True); del rejected
        # Only lab concepts sharing the same harmonized feature; capillary glucose
        # and explicitly different concepts have distinct names in the dictionary.
        lab_features=set(allmaps.loc[allmaps.database.eq('mimic')&allmaps.source_table.eq('labevents'),F]) - {'FiO2','pO2_blood','pCO2_blood','pH_blood','Base_Excess'}
        g,dups=versions(g,db,lab_features); arterial_tags(ref,audit,a,g)
        g['active_at_any_landmark']=False; coverage=[]; eligible={h:set(c.index[c._eligible_end.gt(h*60)]) for h in HOURS}
        # Count effective values after source precedence at each landmark; no patient IDs in report.
        registry=sorted(set(allmaps[F]))
        for h in HOURS:
            mask=active(g,h*60)&g[ID].isin(eligible[h]); g.loc[mask,'active_at_any_landmark']=True
            ct=g.loc[mask].groupby(F)[ID].nunique(); ar=g.loc[mask & g[F].eq('pO2_blood') & g.arterial_confirmed_available_minutes.le(h*60),ID].nunique()
            for f in registry: coverage.append(dict(database=db,feature_name=f,landmark_hours=h,eligible_patients=len(eligible[h]),patients=int(ct.get(f,0)),coverage_pct=100*int(ct.get(f,0))/len(eligible[h]) if eligible[h] else np.nan))
            coverage.append(dict(database=db,feature_name='PaO2_confirmed_candidate',landmark_hours=h,eligible_patients=len(eligible[h]),patients=int(ar),coverage_pct=100*ar/len(eligible[h]) if eligible[h] else np.nan))
        ref.save(g,outdir/'events_versioned',a.format)
        for name in ('outcomes','demographics_raw'):
            p=ref.locate(a.input/db,name); shutil.copy2(p,outdir/p.name)
        if db=='mimic' and (a.input/db/'sofa_reference').is_dir(): shutil.copytree(a.input/db/'sofa_reference',outdir/'sofa_reference')
        stats=dict(database=db,original_events=int(qc[qc.database.eq(db)].accepted.sum()),supplement_accepted=sum(r['accepted'] for r in reports),rejected=int(reason.ne('').sum()),ledger_rows=len(g),active_any_landmark=int(g.active_at_any_landmark.sum()),expected_landmark_rows=sum(len(v) for v in eligible.values()),fio2_fraction_corrected=n_fio,**dups)
        check(stats['original_events']+stats['supplement_accepted']==stats['ledger_rows']+stats['rejected'],'Event balance mismatch')
        del g
        return stats,reports,rejected_q.to_dict('records'),coverage,candidates(ref,audit,a,stage,db),baseline(ref,a,outdir,db)


    def run(a, ref, audit, harm, old, comm, rank, size):
        stage=None; setup=None
        if rank==0:
            try:
                a.output=a.output.resolve(); check(not a.output.exists(),'Output already exists')
                paths={'02':a.events/'02_manifest.json','02a':a.audit/'02a_manifest.json','03a':a.dictionary/'03a_manifest.json','03b':a.input/'03b_manifest.json','03c':a.quality_audit/'03c_manifest.json'}
                m={k:j(v) for k,v in paths.items()}; h={k:ref.sha(v) for k,v in paths.items()}
                check(all(v['complete'] for v in m.values()) and all(m[k]['landmarks_hours']==HOURS for k in ('02a','03a','03b','03c')) and m['02']['horizon_hours']==48,'Upstream incomplete or horizon mismatch')
                for k,sp in [('02',a.extract_script),('02a',a.audit_script),('03b',a.harmonize_script),('03c',a.quality_script)]: check(ref.sha(sp)==m[k]['script_sha256'],f'{k} script hash mismatch')
                for k in ('02','02a','03a'): check(m['03b'][f'stage{k}_manifest_sha256']==h[k],f'{k} manifest hash mismatch')
                check(m['03c']['stage03b_manifest_sha256']==h['03b'] and m['03c']['stage02a_manifest_sha256']==h['02a'],'03c lineage mismatch')
                for name,sha in m['03c']['input_report_sha256'].items(): check(ref.sha(a.input/name)==sha,'03b report hash mismatch')
                check(ref.sha(a.dictionary/'03a_feature_dictionary.csv')==m['03b']['dictionary_sha256'],'Dictionary hash mismatch')
                d,maps=harm.load_mappings(a.dictionary/'03a_feature_dictionary.csv',True); applied=csv(a.input/'03b_applied_mappings.csv')
                check(set(maps[MID])==set(applied[MID]) and len(maps)==m['03b']['applied_mappings']==m['03a']['output_rows']['03a_exact_proposals.csv'] and len(common(maps))==m['03a']['common_exact_proposed_concepts'], 'Applied mappings/common concepts disagree with current dictionary or manifest')
                keys=[MID,'database',SRC,F,'target_unit','conversion_scale','conversion_offset','source_priority']
                for k in keys[-3:]: applied[k]=pd.to_numeric(applied[k],errors='raise')
                pd.testing.assert_frame_equal(applied[keys].sort_values(MID).reset_index(drop=True),maps[keys].sort_values(MID).reset_index(drop=True),check_dtype=False)
                q=pd.read_csv(a.input/'03b_mapping_qc.csv'); check(not q[MID].duplicated().any() and set(q[MID])==set(maps[MID]) and int(q.accepted.sum())==m['03b']['accepted_events']==m['03c']['accepted_events'],'03b/03c counts mismatch')
                a.output.parent.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.03d_',dir=a.output.parent))
                with tempfile.TemporaryDirectory(dir=stage) as tmp:
                    tmp=Path(tmp); [(tmp/db).mkdir() for db in DBS]; aa=SimpleNamespace(input=a.events,cohorts=a.cohorts,mimic_root=a.mimic_root,eicu_root=a.eicu_root,chunksize=a.chunksize)
                    cohorts,dictionaries=harm.prepare_cohorts(ref,aa,m['02'],tmp)
                subtype_path=verify_subtype_eligibility(ref,cohorts,a.audit,HOURS)
                check(ref.sha(subtype_path)==m['03a']['input_sha256'][subtype_path.name],'Subtype audit hash mismatch')
                shutil.copy2(subtype_path,stage/'03d_stroke_type_landmark_eligibility.csv')
                dd={}
                for name in ('d_items','d_labitems'):
                    path=ref.locate(a.events/'mimic',name); check(ref.sha(path)==m['03a']['dictionary_sha256'][name],'Native dictionary hash mismatch'); dd[name]=ref.small(path,a.chunksize).set_index('itemid')
                extra=supplements(d,dd); allmaps=pd.concat([maps,extra],ignore_index=True); check(not allmaps[MID].duplicated().any(),'Mapping ID overlap'); check(not allmaps.groupby(F).target_unit.nunique().gt(1).any(),'Target unit conflict')
                for db in DBS:
                    check(sum(int(cohorts[db]._eligible_end.gt(t*60).sum()) for t in HOURS)==m['03a']['expected_dataset_rows'][db],'Eligibility mismatch')
                    for name in ('outcomes','demographics_raw'): check(ref.sha(ref.locate(a.input/db,name))==ref.sha(ref.locate(a.events/db,name)),'Baseline/outcome mismatch')
                extra.to_csv(stage/'03d_supplemental_mappings.csv',index=False); allmaps.to_csv(stage/'03d_applied_mappings.csv',index=False)
                shutil.copy2(a.input/'03b_screening_ranges.csv',stage/'03d_upstream_screening_ranges.csv')
                original=common(maps); expanded=common(allmaps)
                pd.DataFrame([dict(feature_name=f,target_unit=allmaps.loc[allmaps[F].eq(f),'target_unit'].iloc[0],original_common=f in original,common_point_mapping=f in expanded,model_role='arterial_status_review' if f in ('pO2_blood','pCO2_blood','pH_blood') else 'candidate_common' if f in expanded else 'auxiliary_or_database_specific',approval_status='pending') for f in sorted(set(allmaps[F]))]).to_csv(stage/'03d_feature_registry.csv',index=False)
                pd.DataFrame([dict(feature_name=f,lower=v[0],upper=v[1],basis='provisional broad technical screening; clinical review pending') for f,v in sorted(RANGES.items())]).to_csv(stage/'03d_screening_rules.csv',index=False)
                setup=(None,stage,cohorts,maps,extra,dictionaries,{(x['database'],x['source_table']):x for x in m['02']['sources']},q,h,len(original),len(expanded))
            except Exception:
                if stage: shutil.rmtree(stage,ignore_errors=True)
                setup=(traceback.format_exc(),)+(None,)*10
        if comm: setup=comm.bcast(setup,root=0)
        err,stage,cohorts,maps,extra,dictionaries,expected,q,h,norig,ncommon=setup
        if err: raise RuntimeError(err)
        result=[]; errors=[]
        for i,db in enumerate(DBS):
            if i%size!=rank:continue
            try: result.append(run_db(ref,harm,audit,old,a,stage,db,cohorts[db],maps,extra,dictionaries,expected,q))
            except Exception: errors.append(db+': '+traceback.format_exc())
        allres=comm.gather((result,errors),root=0) if comm else [(result,errors)]; err=None
        if rank==0:
            try:
                e=[x for _,es in allres for x in es]; check(not e,'\n'.join(e)); results=[r for rs,_ in allres for r in rs]; check(len(results)==2,'Missing database')
                for i,name in enumerate(('database_qc','supplement_qc','rejection_qc','landmark_coverage','intervention_candidates_qc','baseline_qc')):
                    rows=[r[i] for r in results] if i==0 else [x for r in results for x in r[i]]; pd.DataFrame(rows).to_csv(stage/f'03d_{name}.csv',index=False)
                manifest=dict(complete=True,stage='03d',script_sha256=ref.sha(Path(__file__)),upstream_manifest_sha256=h,mpi_ranks=size,landmarks_hours=HOURS,original_common_concepts=norig,expanded_common_point_concepts=ncommon,supplemental_mappings=len(extra),provisional=True,version_rule='AV <= landmark < valid_until_minutes; null end means open; resolve BEFORE ratios/scores/summaries',intervention_candidates_only=True,sofa_reference_only=True,notes=['No patient exclusion, imputation or derived score computation.','All original common concepts from the current dictionary remain in registry, even if a landmark has no valid data.','stroke_type is fixed cohort metadata in baseline_candidates and demographics_raw; not a predictor.','MIMIC labevents priority for unambiguous exact-time compatible concept overlap; ambiguous specimens or disagreement within lab retained for review. Same specimen/time/concept/value repeated labs versioned; different specimens preserved.','eICU exact-value cross-source preference is provisional, not an official ground-truth rule.','Candidate intervention files are restricted raw evidence, not predictors; no inference from unknown availability or future interval totals.','Screening ranges, eICU polys and respiratory units provisional. Baseline proposals use age top-code 90 and broad ethnicity groups; source-native baseline retained.','Confirmed arterial availability is separate from generic blood gas measurement availability.'],reference_bg=REF_BG,reference_neutrophils='https://github.com/eth-mds/ricu/blob/main/inst/extdata/config/concept-dict.json')
                (stage/'03d_manifest.json').write_text(json.dumps(manifest,indent=2)); check(not a.output.exists(),'Output exists'); stage.rename(a.output); print('Completed:',a.output,flush=True)
            except Exception: err=traceback.format_exc(); shutil.rmtree(stage,ignore_errors=True)
        if comm: err=comm.bcast(err,root=0)
        if err: raise RuntimeError(err)

    return SimpleNamespace(**{k: v for k, v in locals().items() if not k.startswith("_")})


# Instantiate isolated namespaces. No imports of the four legacy files.
DICTIONARY = _stage03a_namespace()
HARMONIZE = _stage03b_namespace()
QUALITY = _stage03c_namespace()
FINALIZE = _stage03d_namespace()

# Public API used by Stage 04 (and useful for regression tests).
prepare_cohorts = HARMONIZE.prepare_cohorts
load_mappings = HARMONIZE.load_mappings
valid_value = HARMONIZE.valid_value
process_source = HARMONIZE.process_source
COLS = HARMONIZE.COLS
active = FINALIZE.active


def load_stage02(path):
    """Adapt the integrated Stage 02 event reader to the legacy 03b/d API."""
    spec = importlib.util.spec_from_file_location('p6_integrated_stage02', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Stage 02: {path}')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    for name in ('event_batches', 'schema', 'labels_for', 'VITAL', 'prepare',
                 'sha', 'locate', 'small', 'Sink', 'save', 'subtype_landmark_report'):
        if not hasattr(ref, name):
            raise ValueError(f'Integrated Stage 02 required: missing {name}')
    def event_batches(_ref, path, size, names):
        return ref.event_batches(path, size, names)
    audit = SimpleNamespace(event_batches=event_batches, schema=ref.schema,
                            labels_for=ref.labels_for, VITAL=ref.VITAL)
    return ref, audit


def verify_subtype_eligibility(ref, cohorts, audit_dir, landmarks):
    """Check the persisted Stage 02a subtype audit against patient-level metadata."""
    path = audit_dir / '02a_stroke_type_landmark_eligibility.csv'
    manifest = json.loads((audit_dir / '02a_manifest.json').read_text())
    actual = pd.read_csv(path)
    expected = pd.DataFrame([row for db, c in cohorts.items()
                             for row in ref.subtype_landmark_report(db, c, landmarks)])
    keys = ['database', 'landmark_hours', 'stroke_type']
    counts = ['eligible_patients', 'deaths', 'survivors']
    percentages = ['mortality_pct', 'eligible_cohort_pct']
    if (len(actual) != manifest['output_rows'][path.name]
            or actual.duplicated(keys).any()
            or set(actual.columns) != set(keys + counts + percentages)):
        raise ValueError('Invalid Stage 02a stroke type landmark audit')
    actual = actual.set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()
    if not actual.index.equals(expected.index):
        raise ValueError('Stage 02a stroke type landmark keys disagree')
    for col in counts:
        if not pd.to_numeric(actual[col], errors='raise').eq(expected[col]).all():
            raise ValueError(f'Stage 02a stroke type landmark count mismatch: {col}')
    for col in percentages:
        if not np.allclose(pd.to_numeric(actual[col], errors='raise'),
                           pd.to_numeric(expected[col], errors='raise'),
                           rtol=0, atol=1e-10, equal_nan=True):
            raise ValueError(f'Stage 02a stroke type landmark percentage mismatch: {col}')
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True, help='Integrated Stage 02 output')
    p.add_argument('--cohorts', type=Path, required=True, help='Stage 01 output')
    p.add_argument('--output', type=Path, required=True, help='New Stage 03 output')
    p.add_argument('--audit', type=Path, help='Default: INPUT/02a_audit')
    p.add_argument('--extract-script', type=Path, default=Path(__file__).with_name('02_extract_p6_events.py'))
    p.add_argument('--mimic-root', type=Path, default=Path('/home/ddimopoulos/Datasets/00_Datasets/mimic-iv-3_1'))
    p.add_argument('--eicu-root', type=Path, default=Path('/home/ddimopoulos/Datasets/00_Datasets/eicu-2_0'))
    p.add_argument('--mimic-sofa', type=Path, default=Path('/home/ddimopoulos/Datasets/00_Datasets/mimic-iv-3_1/derived/sofa.csv'))
    p.add_argument('--skip-sofa-reference', action='store_true')
    p.add_argument('--use-provisional', action='store_true')
    p.add_argument('--chunksize', type=int, default=250000)
    p.add_argument('--format', choices=['parquet','csv'], default='parquet')
    a = p.parse_args(argv)
    if a.chunksize < 1 or not a.use_provisional:
        p.error('Positive chunksize and explicit --use-provisional required')
    if int(pd.__version__.split('.')[0]) < 2:
        p.error('pandas >= 2 required')
    if a.format == 'parquet':
        try: import pyarrow.parquet
        except ImportError: p.error('Parquet requires pyarrow')
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD; rank, n = comm.Get_rank(), comm.Get_size()
    except ImportError:
        if any(k in os.environ for k in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','PMIX_RANK')):
            raise RuntimeError('mpi4py required under MPI')
        comm, rank, n = None, 0, 1
    a.input = a.input.resolve(); a.output = a.output.resolve(); a.cohorts = a.cohorts.resolve()
    a.audit = a.audit.resolve() if a.audit else a.input/'02a_audit'
    a.extract_script = a.extract_script.resolve()
    a.audit_script = a.extract_script  # same file and hash in integrated Stage 02
    a.harmonize_script = a.quality_script = Path(__file__).resolve()
    ref, audit = load_stage02(a.extract_script)
    # Rank 0 owns the whole run. All sub-stage products are retained, but final
    # publication is atomic and never overwrites a previous experiment.
    setup = None
    if rank == 0:
        work = None
        try:
            if a.output.exists(): raise FileExistsError(a.output)
            if any(a.output.is_relative_to(x) for x in (a.input, a.cohorts, a.audit)):
                raise ValueError('Output must not be inside an upstream directory')
            m2 = json.loads((a.input/'02_manifest.json').read_text())
            ma = json.loads((a.audit/'02a_manifest.json').read_text())
            if not m2['complete'] or not ma['complete'] or m2['horizon_hours'] != 48 or ma['landmarks_hours'] != DICTIONARY.LANDMARKS:
                raise ValueError('Stage 02 and its full 16-landmark audit must be complete')
            if ref.sha(a.extract_script) != m2['script_sha256'] or ref.sha(a.extract_script) != ma['script_sha256'] or ref.sha(a.extract_script) != ma['stage02_script_sha256']:
                raise ValueError('Integrated Stage 02 script hash mismatch; use the exact script that produced the input')
            if ref.sha(a.input/'02_manifest.json') != ma['stage02_manifest_sha256']:
                raise ValueError('Stage 02 audit lineage mismatch')
            if ref.sha(a.cohorts/'01_cohort_manifest.json') != m2['stage01_manifest_sha256']:
                raise ValueError('Stage 01 cohort manifest mismatch')
            if not a.skip_sofa_reference and not a.mimic_sofa.is_file():
                raise FileNotFoundError(a.mimic_sofa)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix='.03_pipeline_', dir=a.output.parent))
            print('03a: building feature dictionary', flush=True)
            DICTIONARY.build(SimpleNamespace(input=a.audit, events=a.input, output=work/'03a_dictionary'))
            # Detect drift before the expensive transformation (03d repeats it).
            _, maps = HARMONIZE.load_mappings(work/'03a_dictionary'/'03a_feature_dictionary.csv', True)
            md = json.loads((work/'03a_dictionary'/'03a_manifest.json').read_text())
            n_common = len(FINALIZE.common(maps))
            if len(maps) != md['output_rows']['03a_exact_proposals.csv'] or n_common != md['common_exact_proposed_concepts']:
                raise ValueError('Exact mappings/common concepts disagree with the current dictionary manifest.')
            if len(maps) != 460 or n_common != 74:
                print(f'WARNING: Previous registry had 460 exact mappings / 74 common concepts; current registry has {len(maps)} / {n_common}. Review dictionary drift before modeling.', flush=True)
            setup = (work, None)
        except Exception:
            if work is not None:
                (work/'03_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
            setup = (work, traceback.format_exc())
    if comm: setup = comm.bcast(setup, root=0)
    work, error = setup
    if error: raise RuntimeError(error + (f'\nDiagnostic files: {work}' if work else ''))
    common = vars(a).copy()
    common.update(events=a.input, dictionary=work/'03a_dictionary', quality_audit=work/'03c_audit')
    def args_for(input_dir, output_dir):
        return SimpleNamespace(**(common | {'input':input_dir, 'output':output_dir}))
    error = None
    try:
        if rank == 0: print('03b: harmonizing point events', flush=True)
        HARMONIZE.run(args_for(a.input, work/'03b_harmonized_events'), ref, audit, comm, rank, n)
        if rank == 0: print('03c: validating harmonized events', flush=True)
        QUALITY.run(args_for(work/'03b_harmonized_events', work/'03c_audit'), ref, HARMONIZE, comm, rank, n)
        if rank == 0: print('03d: screening and versioning the final ledger', flush=True)
        FINALIZE.run(args_for(work/'03b_harmonized_events', work/'03d_final'), ref, audit, HARMONIZE, QUALITY, comm, rank, n)
    except Exception:
        error = traceback.format_exc()
    errors = comm.gather(error, root=0) if comm else [error]
    error = None
    if rank == 0:
        try:
            failures = [e for e in errors if e]
            if failures: raise RuntimeError('\n'.join(failures))
            # Keep Stage 03d files at root: the downstream input contract remains
            # intact. 03b and other intermediate reports remain in subdirectories.
            final = work/'03d_final'
            for path in final.iterdir():
                if (work/path.name).exists(): raise FileExistsError(work/path.name)
                path.rename(work/path.name)
            final.rmdir()
            mf = {'03a':work/'03a_dictionary'/'03a_manifest.json',
                  '03b':work/'03b_harmonized_events'/'03b_manifest.json',
                  '03c':work/'03c_audit'/'03c_manifest.json',
                  '03d':work/'03d_manifest.json'}
            m = {k:json.loads(v.read_text()) for k,v in mf.items()}
            if not all(v['complete'] for v in m.values()): raise ValueError('Incomplete sub-stage')
            summary = dict(complete=True, stage='03', script_sha256=ref.sha(Path(__file__)),
                           stage02_manifest_sha256=ref.sha(a.input/'02_manifest.json'),
                           stage02a_manifest_sha256=ref.sha(a.audit/'02a_manifest.json'),
                           manifests={k:{'path':str(v.relative_to(work)),'sha256':ref.sha(v)} for k,v in mf.items()},
                           mpi_ranks=n, landmarks_hours=DICTIONARY.LANDMARKS,
                           applied_initial_mappings=m['03b']['applied_mappings'],
                           supplemental_mappings=m['03d']['supplemental_mappings'],
                           original_common_concepts=m['03d']['original_common_concepts'],
                           expanded_common_point_concepts=m['03d']['expanded_common_point_concepts'],
                           provisional=True, sofa_reference_included=m['03b']['sofa_reference'] is not None,
                           stroke_type_policy='Fixed Stage 01 cohort metadata; preserved in baseline_candidates and demographics_raw; not a predictor.',
                           stroke_type_landmark_audit_sha256=ref.sha(work/'03d_stroke_type_landmark_eligibility.csv'))
            # The existing Stage 04 expects 530 mappings and 93 common concepts.
            # Report deviation explicitly without silently changing that contract.
            summary['stage04_legacy_registry_match'] = (summary['applied_initial_mappings']+summary['supplemental_mappings']==530 and summary['expanded_common_point_concepts']==93)
            if not summary['stage04_legacy_registry_match']:
                print('WARNING: Stage 04 legacy registry expects 530 mappings and 93 common concepts; review 03_run_summary.json.', flush=True)
            (work/'03_run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            if a.output.exists(): raise FileExistsError(a.output)
            work.rename(a.output)
            print('Completed:', a.output, flush=True)
        except Exception:
            error = traceback.format_exc()
            if work.exists():
                (work/'03_error.txt').write_text(error,encoding='utf-8')
                error += f'\nDiagnostic files: {work}'
    if comm: error = comm.bcast(error,root=0)
    if error: raise RuntimeError(error)


if __name__ == '__main__':
    main()
