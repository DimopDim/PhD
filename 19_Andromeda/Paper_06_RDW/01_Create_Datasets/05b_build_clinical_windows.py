"""P6 Stage 05b: doctor-selected observations and scores at each eligible ICU landmark."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# From DimopDim/PhD: feature_mapping_76.csv, restricted to the requested panel.
MAP = """mimic|labevents|50802|Base Excess|Base_Excess|mEq/L
mimic|labevents|50813|Lactate|Lactate|mmol/L
mimic|labevents|51006|Urea Nitrogen|BUN|mg/dL
mimic|labevents|50821|pO2|pO2|mmHg
mimic|labevents|50861|Alanine Aminotransferase (ALT)|Alanine_Aminotransferase_(ALT)|IU/L
mimic|labevents|50868|Anion Gap|Anion_Gap|mEq/L
mimic|labevents|50878|Asparate Aminotransferase (AST)|Asparate_Aminotransferase_(AST)|IU/L
mimic|labevents|50882|Bicarbonate|Bicarbonate|mEq/L
mimic|labevents|50902|Chloride|Chloride|mEq/L
mimic|labevents|50912|Creatinine|Creatinine|mg/dL
mimic|labevents|50931|Glucose|Glucose|mg/dL
mimic|labevents|50971|Potassium|Potassium|mEq/L
mimic|labevents|50983|Sodium|Sodium|mEq/L
mimic|labevents|51222|Hemoglobin|Hemoglobin|g/dL
mimic|labevents|51237|INR(PT)|INR(PT)|ratio
mimic|labevents|51248|MCH|MCH|pg
mimic|labevents|51249|MCHC|MCHC|g/dL
mimic|labevents|51250|MCV|MCV|fL
mimic|labevents|51274|PT|PT|sec
mimic|labevents|51275|PTT|PTT|sec
mimic|chartevents|220045|Heart Rate|Heart_Rate_(bpm)|bpm
mimic|chartevents|220180|Non Invasive Blood Pressure diastolic|Non_Invasive_Blood_Pressure_diastolic_(mmHg)|mmHg
mimic|chartevents|220179|Non Invasive Blood Pressure systolic|Non_Invasive_Blood_Pressure_systolic_(mmHg)|mmHg
mimic|chartevents|220181|Non Invasive Blood Pressure mean|Non_Invasive_Blood_Pressure_mean_(mmHg)|mmHg
mimic|chartevents|220210|Respiratory Rate|Respiratory_Rate_(insp/min)|insp/min
mimic|chartevents|220277|O2 saturation pulseoxymetry|O2_saturation_pulseoxymetry_(%)|%
mimic|labevents|50910|Creatine Kinase (CK)|CK_(CPK)|IU/L
mimic|chartevents|223761|Temperature Fahrenheit|Temperature_Fahrenheit_(F)|F
mimic|chartevents|223835|Inspired O2 Fraction|Inspired_O2_Fraction|%
mimic|labevents|50885|Bilirubin, Total|Total_Bilirubin|mg/dL
mimic|labevents|50954|Lactate Dehydrogenase (LD)|LDH|IU/L
mimic|chartevents|220050|Arterial Blood Pressure systolic|Arterial_Blood_Pressure_systolic_(mmHg)|mmHg
mimic|chartevents|220051|Arterial Blood Pressure diastolic|Arterial_Blood_Pressure_diastolic_(mmHg)|mmHg
mimic|chartevents|220052|Arterial Blood Pressure mean|Arterial_Blood_Pressure_mean_(mmHg)|mmHg
mimic|labevents|51003|Troponin T|Troponin-T|ng/mL
mimic|labevents|50866|Ammonia|Ammonia|umol/L
mimic|labevents|50889|C-Reactive Protein|C_Reactive_Protein_(CRP)|mg/L
mimic|labevents|51214|Fibrinogen, Functional|Fibrinogen|mg/dL
mimic|chartevents|225664|Glucose finger stick (range 70-100)|Glucose_finger_stick_(range_70-100)|mg/dL
mimic|labevents|50911|Creatine Kinase, MB Isoenzyme|CK-MB|ng/mL
mimic|chartevents|220074|Central Venous Pressure|Central_Venous_Pressure_(mmHg)|mmHg
eicu|lab|7|Base Excess|Base_Excess|mEq/L
eicu|lab|1|lactate|Lactate|mmol/L
eicu|lab|1|BUN|BUN|mg/dL
eicu|lab|7|paO2|pO2|mmHg
eicu|lab|1|ALT (SGPT)|Alanine_Aminotransferase_(ALT)|IU/L
eicu|lab|1|anion gap|Anion_Gap|mEq/L
eicu|lab|1|AST (SGOT)|Asparate_Aminotransferase_(AST)|IU/L
eicu|lab|1|bicarbonate|Bicarbonate|mEq/L
eicu|lab|1|chloride|Chloride|mEq/L
eicu|lab|1|creatinine|Creatinine|mg/dL
eicu|lab|1|glucose|Glucose|mg/dL
eicu|lab|1|potassium|Potassium|mEq/L
eicu|lab|1|sodium|Sodium|mEq/L
eicu|lab|3|Hgb|Hemoglobin|g/dL
eicu|lab|3|PT - INR|INR(PT)|ratio
eicu|lab|3|MCH|MCH|pg
eicu|lab|3|MCHC|MCHC|g/dL
eicu|lab|3|MCV|MCV|fL
eicu|lab|3|PT|PT|sec
eicu|lab|3|PTT|PTT|sec
eicu|nursecharting||Heart Rate|Heart_Rate_(bpm)|bpm
eicu|nursecharting||Non-Invasive BP Diastolic|Non_Invasive_Blood_Pressure_diastolic_(mmHg)|mmHg
eicu|nursecharting||Non-Invasive BP Systolic|Non_Invasive_Blood_Pressure_systolic_(mmHg)|mmHg
eicu|nursecharting||Non-Invasive BP Mean|Non_Invasive_Blood_Pressure_mean_(mmHg)|mmHg
eicu|nursecharting||Respiratory Rate|Respiratory_Rate_(insp/min)|insp/min
eicu|nursecharting||O2 Saturation|O2_saturation_pulseoxymetry_(%)|%
eicu|lab|1|CPK|CK_(CPK)|IU/L
eicu|nursecharting||Temperature (F)|Temperature_Fahrenheit_(F)|F
eicu|lab|7|FiO2|Inspired_O2_Fraction|%
eicu|lab|1|total bilirubin|Total_Bilirubin|mg/dL
eicu|lab|1|LDH|LDH|IU/L
eicu|nursecharting||Invasive BP Systolic|Arterial_Blood_Pressure_systolic_(mmHg)|mmHg
eicu|nursecharting||Invasive BP Diastolic|Arterial_Blood_Pressure_diastolic_(mmHg)|mmHg
eicu|nursecharting||Invasive BP Mean|Arterial_Blood_Pressure_mean_(mmHg)|mmHg
eicu|lab|1|troponin - T|Troponin-T|ng/mL
eicu|lab|4|ammonia|Ammonia|umol/L
eicu|lab|4|CRP|C_Reactive_Protein_(CRP)|mg/L
eicu|lab|3|fibrinogen|Fibrinogen|mg/dL
eicu|lab|4|bedside glucose|Glucose_finger_stick_(range_70-100)|mg/dL
eicu|lab|1|CPK-MB|CK-MB|ng/mL
eicu|nursecharting||CVP|Central_Venous_Pressure_(mmHg)|mmHg
mimic|chartevents|220602|Chloride (serum)|Chloride_(serum)|mEq/L"""
PANEL = """Alanine_Aminotransferase_(ALT)
Albumin
Ammonia
Anion_Gap
Arterial_Blood_Pressure_diastolic_(mmHg)
Arterial_Blood_Pressure_mean_(mmHg)
Arterial_Blood_Pressure_systolic_(mmHg)
Asparate_Aminotransferase_(AST)
Base_Excess
Bicarbonate
BUN
C_Reactive_Protein_(CRP)
Central_Venous_Pressure_(mmHg)
Chloride
Chloride_(serum)
CK_(CPK)
CK-MB
Creatinine
Differential-Lymphs
Differential-Neuts
Fibrinogen
GCS
Glucose_finger_stick_(range_70-100)
Heart_Rate_(bpm)
Hemoglobin
INR(PT)
Inspired_O2_Fraction
Lactate
LDH
MCH
MCHC
MCV
Non_Invasive_Blood_Pressure_diastolic_(mmHg)
Non_Invasive_Blood_Pressure_mean_(mmHg)
Non_Invasive_Blood_Pressure_systolic_(mmHg)
O2_saturation_pulseoxymetry_(%)
Platelet_Count
pO2
Potassium
PT
PTT
RDW
Respiratory_Rate_(insp/min)
Sodium
Temperature_Fahrenheit_(F)
Total_Bilirubin
Troponin-T
White_Blood_Cells
Glucose""".splitlines()
EXISTING = {"White_Blood_Cells":"WBC", "Platelet_Count":"Platelets", "GCS":"GCS", "RDW":"RDW", "Albumin":"Albumin"}
DIFF = {"Lymphocytes_pct":"Differential-Lymphs", "Neutrophils_pct":"Differential-Neuts"}
RATIOS = ["ANC","NLR","PLR","RAR"]
STATS = ["max","mean","median","min"]
KEYS = ["patient_id","stay_id","landmark_hours"]
Y = "in_hospital_mortality"


def read(p, **kw):
    return pd.read_csv(p, dtype="string", keep_default_na=False, **kw)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def normal(u):
    return (u.str.strip().str.lower().str.replace("µ","u",regex=False).str.replace("μ","u",regex=False)
            .str.replace("°","",regex=False).str.replace(" ","",regex=False))


def convert(g, concept, target, db, table):
    x = pd.to_numeric(g.value, errors="coerce").astype(float)
    x = x.where(np.isfinite(x) & x.ne(999999))
    unit = normal(g.unit.where(g.unit.ne(""),g.unit_interface))
    aliases = {"iu/l":["iu/l","u/l","units/l","unit/l"], "meq/l":["meq/l","mmol/l"],
               "mmol/l":["mmol/l"], "ratio":["ratio","pt/inr","inr"], "sec":["sec","s","seconds","secs"],
               "bpm":["bpm","beats/min"], "insp/min":["insp/min","breaths/min","bpm"],
               "f":["f","degf","fahrenheit"], "%":["%","percent"], "umol/l":["umol/l","mcmol/l"]}
    key = target.lower()
    ok = unit.isin(aliases.get(key,[key]))
    # Missing units follow the mapped assay/chart field's native convention.
    empty = unit.eq("")
    factor = pd.Series(1.0,index=g.index)
    if concept == "Ammonia":
        mass = unit.isin(["mcg/dl","ug/dl"]) | (empty & (db=="eicu"))
        factor.loc[mass] = 1/1.7031
        ok |= mass
    if concept == "C_Reactive_Protein_(CRP)":
        mass = unit.eq("mg/dl") | (empty & (db=="eicu"))
        factor.loc[mass] = 10
        ok |= mass
    if concept == "Troponin-T":
        small = unit.isin(["ng/l","pg/ml"])
        factor.loc[small] = .001
        ok |= small
    if concept == "Inspired_O2_Fraction":
        fraction = x.gt(0) & x.le(1)
        factor.loc[fraction] = 100
        ok |= unit.isin(["fraction","ratio"])
        x = x.where(x.gt(0) & x.le(100))
    return (x*factor).where(ok | empty)


def spool(data, db, rows, tmp, chunksize):
    cols = ["stay_id","patient_id","source_itemid","source_variable","value","unit","unit_interface",
            "event_offset_minutes","available_offset_minutes"]
    mapping = pd.DataFrame([l.split("|") for l in MAP.splitlines()],
                           columns=["db","table","id","label","concept","target"])
    links = rows[["stay_id","patient_id"]].drop_duplicates().set_index("stay_id",verify_integrity=True).patient_id
    audit = []
    def append(g, concept, val):
        clock = pd.to_numeric(g.available_offset_minutes,errors="coerce")
        time = pd.to_numeric(g.event_offset_minutes,errors="coerce")
        ok = val.notna() & time.between(0,2880) & clock.between(0,2880) & clock.ge(time)
        if not g.stay_id.map(links).eq(g.patient_id).all():
            raise ValueError("Stage 02/05 patient mismatch")
        if ok.any():
            part = pd.DataFrame({"stay_id":g.stay_id,"minute":clock,"value":val}).loc[ok]
            p = tmp/f"concept_{PANEL.index(concept)}.csv"
            part.to_csv(p,mode="a",header=not p.exists(),index=False)
        return ok
    for table, rules in mapping.loc[mapping.db.eq(db)].groupby("table"):
        use_id = rules.id.ne("").all()
        join = ["source_itemid","source_variable"] if use_id else ["source_variable"]
        rules = rules.rename(columns={"id":"source_itemid","label":"source_variable"})
        rules["source_variable"] = rules.source_variable.str.strip().str.lower()
        filename = data/"02_raw_events"/db/(table+".csv.gz")
        for chunk in read(filename,usecols=cols,chunksize=chunksize):
            chunk = chunk.loc[chunk.stay_id.isin(links.index)].copy()
            chunk["source_variable"] = chunk.source_variable.str.strip().str.lower()
            chunk["source_itemid"] = chunk.source_itemid.str.replace(r"\.0+$","",regex=True)
            hits = chunk.merge(rules,on=join,validate="many_to_one")
            for (concept,target), g in hits.groupby(["concept","target"]):
                val = convert(g,concept,target,db,table)
                kept = append(g,concept,val)
                counts = g.assign(accepted=kept).groupby(["unit","unit_interface","accepted"]).size()
                audit.extend((concept,table,*k,int(v)) for k,v in counts.items())
    p = data/"03a_harmonized_labs_v2"/db/"labs.csv.gz"
    for chunk in read(p,usecols=["patient_id","stay_id","concept","value","event_offset_minutes","available_offset_minutes"],chunksize=chunksize):
        for k,g in chunk.loc[chunk.stay_id.isin(links.index) & chunk.concept.isin(DIFF)].groupby("concept"):
            keep = append(g, DIFF[k], pd.to_numeric(g.value,errors="raise"))
            audit.append((DIFF[k],"03a","%","",True,int(keep.sum())))
    cols = ["concept","source","unit","unit_interface","accepted","events"]
    return pd.DataFrame(audit,columns=cols).groupby(cols[:-1],as_index=False).events.sum()


def demographics(root, data, db, rows):
    f = data/"01_cohorts"/(db+"_stroke_first_icu_stay.csv.gz")
    if db=="mimic":
        native = read(f,usecols=["stay_id","subject_id","hadm_id","icu_los_days"])
        files = [root/"hosp"/("admissions"+s) for s in [".csv.gz",".csv",".parquet"]]
        path = next((p for p in files if p.is_file()),None)
        if path is None:
            raise FileNotFoundError(root/"hosp/admissions.csv.gz")
        cols = ["subject_id","hadm_id","race"]
        race = pd.read_parquet(path,columns=cols).astype("string") if path.suffix==".parquet" else read(path,usecols=cols)
        native = native.merge(race,on=cols[:2],how="left",validate="many_to_one")
        native["hospital_stay_id"] = native.hadm_id
    else:
        native = read(f,usecols=["patientunitstayid","uniquepid","patienthealthsystemstayid","ethnicity","icu_los_days"])
        native = native.rename(columns={"patientunitstayid":"stay_id","uniquepid":"subject_id","ethnicity":"race",
                                        "patienthealthsystemstayid":"hospital_stay_id"})
    native = native.set_index("stay_id",verify_integrity=True)
    if not rows.stay_id.map(native.subject_id).eq(rows.patient_id).fillna(False).all():
        raise ValueError("Stage 01/05 patient mismatch")
    return native


def build(data, db, dest, root, chunksize):
    src = data/"05_mortality_windows"/db/"mortality_windows.csv.gz"
    base = read(src)
    base["landmark_hours"] = pd.to_numeric(base.landmark_hours,errors="raise")
    if base.duplicated(["stay_id","landmark_hours"]).any() or not base.landmark_hours.isin(range(3,49,3)).all():
        raise ValueError("Unexpected landmark keys")
    native = demographics(root,data,db,base)
    dest.mkdir()
    features = {}
    with tempfile.TemporaryDirectory(dir=dest) as work:
        tmp = Path(work)
        audit = spool(data,db,base,tmp,chunksize)
        audit.to_csv(dest/"source_audit.csv",index=False)
        for concept in PANEL+RATIOS:
            if concept in EXISTING or concept in RATIOS:
                for stat in STATS:
                    features[f"{concept}_({stat.title()})"] = pd.to_numeric(base[f"{EXISTING.get(concept,concept)}_{stat}"].replace("",pd.NA))
                continue
            path = tmp/f"concept_{PANEL.index(concept)}.csv"
            obs = pd.read_csv(path,dtype={"stay_id":"string"}) if path.exists() else pd.DataFrame(columns=["stay_id","minute","value"])
            values = pd.DataFrame(np.nan,index=base.index,columns=STATS)
            for hour, window in base.groupby("landmark_hours"):
                subset = obs.loc[obs.minute.le(60*hour)]
                if len(subset):
                    stats = subset.groupby("stay_id").value.agg(STATS)
                    values.loc[window.index,STATS] = stats.reindex(window.stay_id).to_numpy()
            for stat in STATS:
                features[f"{concept}_({stat.title()})"] = values[stat]
    features.update(age=base.age,gender=base.sex,race=base.stay_id.map(native.race),BMI=base.BMI,SOFA=base.SOFA)
    frame = pd.DataFrame(features).replace("",pd.NA)
    meta = base[KEYS+[Y]].copy()
    meta["hospital_stay_id"] = base.stay_id.map(native.hospital_stay_id)
    meta["los"] = base.stay_id.map(native.icu_los_days)
    pd.concat([meta,frame],axis=1).to_csv(dest/"mortality_windows.csv.gz",index=False)
    coverage = frame.notna().groupby(base.landmark_hours).sum().astype(int)
    coverage.to_csv(dest/"feature_coverage.csv")
    missing = list(frame.columns[frame.isna().all()])
    print(db,len(frame),"rows,",len(features),"predictor columns; entirely missing:",missing,flush=True)
    return list(features), {"input_sha256":digest(src),"rows":len(frame),"entirely_missing":missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--mimic-root",type=Path,required=True)
    parser.add_argument("--chunksize",type=int,default=200000)
    args = parser.parse_args()
    data = args.run_dir/"data"
    out = data/"05b_clinical_mortality_windows"
    if out.exists() or args.chunksize<1:
        parser.error("Output already exists or invalid chunksize")
    with tempfile.TemporaryDirectory(dir=data) as work:
        staged = Path(work)/"result"
        staged.mkdir()
        manifest = {"script_sha256":digest(Path(__file__)), "target":Y,"databases":{}}
        for db in ["mimic","eicu"]:
            names,meta = build(data,db,staged/db,args.mimic_root,args.chunksize)
            manifest["databases"][db] = meta
        (staged/"predictor_columns.json").write_text(json.dumps(names,indent=2),encoding="utf8")
        (staged/"05b_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        staged.rename(out)
    print(out)


if __name__=="__main__":
    main()
