"""Add age, recorded sex and admission BMI to the existing P6 landmark rows."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


CSV = dict(dtype="string", keep_default_na=False)
HOURS = tuple(range(3, 49, 3))
# (kind, metric priority, permitted source units, multiplier to metres or kilograms)
ITEMS = {
    "226730": ("height", 0, {"cm"}, 0.01),
    "226707": ("height", 1, {"in", "inch", "inches"}, 0.0254),
    "226512": ("weight", 0, {"kg", "kgs", "kilogram", "kilograms"}, 1.0),
    "226531": ("weight", 1, {"lb", "lbs", "pound", "pounds"}, 0.45359237),
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def positive(series):
    v = pd.to_numeric(series, errors="coerce").astype(float)
    return v.where(np.isfinite(v) & v.gt(0) & v.ne(999999))


def mimic_measurements(path, cohort, expected, chunk_size):
    cols = ["database", "source_table", "source_itemid", "patient_id", "stay_id", "unit",
            "value", "event_offset_minutes", "available_offset_minutes"]
    parts, audits = [], []
    scanned = 0
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunk_size, **CSV):
        scanned += len(chunk)
        ids = chunk.source_itemid.str.strip().str.replace(r"\.0+$", "", regex=True)
        x = chunk.loc[ids.isin(ITEMS)].copy()
        if x.empty:
            continue
        x["item"] = ids.loc[x.index]
        if (not x.database.eq("MIMIC-IV").all() or not x.source_table.eq("chartevents").all()
                or not x.stay_id.isin(cohort.index).all()
                or not x.stay_id.map(cohort.patient_id).eq(x.patient_id).all()):
            raise ValueError("Unexpected MIMIC source or patient/stay linkage")
        x["value"] = positive(x.value)
        x["time"] = pd.to_numeric(x.event_offset_minutes, errors="raise")
        known = x.available_offset_minutes.ne("")
        x["ready"] = pd.to_numeric(x.available_offset_minutes.replace("", np.nan), errors="raise")
        limit = x.stay_id.map(cohort.end_minutes)
        if (not x.time.between(0, limit).fillna(False).all()
                or not x.ready[known].between(x.time[known], limit[known]).fillna(False).all()):
            raise ValueError("MIMIC measurement outside its Stage 02 interval")
        for item, group in x.groupby("item"):
            kind, priority, units, factor = ITEMS[item]
            group = group.copy()
            unit_ok = group.unit.str.strip().str.lower().isin(units)
            group["decision"] = np.select(
                [~unit_ok.to_numpy(dtype=bool), group.value.isna(), group.ready.isna()],
                ["unexpected_unit", "invalid_value", "unknown_availability"], default="accepted")
            audits.append(group.groupby(["item","unit","decision"]).size().rename("events").reset_index())
            group = group.loc[group.decision.eq("accepted")].copy()
            group["value"] *= factor
            group["kind"], group["priority"] = kind, priority
            parts.append(group[["stay_id","kind","ready","time","priority","value"]])
    if scanned != expected:
        raise ValueError(f"Stage 02 reports {expected} chartevents; read {scanned}")
    audit_cols = ["item","unit","decision","events"]
    audit = (pd.concat(audits).groupby(audit_cols[:3], as_index=False).events.sum()
             if audits else pd.DataFrame(columns=audit_cols))
    if not parts or all(p.empty for p in parts):
        return pd.DataFrame(columns=["bmi", "bmi_ready"], index=pd.Index([], name="stay_id"), dtype=float), audit
    obs = pd.concat(parts, ignore_index=True)
    # At the earliest known release use the earlier observation, then metric item.
    # Median reduces repeated rows of that item with identical timestamps.
    by = ["stay_id","kind","ready","time","priority"]
    first = obs.groupby(by, as_index=False).value.median().sort_values(by).drop_duplicates(["stay_id","kind"])
    values = first.pivot(index="stay_id", columns="kind", values="value").reindex(columns=["height","weight"])
    times = first.pivot(index="stay_id", columns="kind", values="ready").reindex(columns=["height","weight"])
    return pd.DataFrame({"bmi": values.weight / values.height.pow(2),
                         "bmi_ready": times.max(axis=1, skipna=False)}), audit


def add(db, data, staged, raw, prior, size):
    src = data/"04b_gcs_windows"/db/"lab_gcs_windows.csv.gz"
    rows = pd.read_csv(src, **CSV)
    cols_before = rows.columns
    if set(["age", "sex", "BMI"]) & set(cols_before):
        raise ValueError("Demographic columns already exist in the input")
    rows["landmark_hours"] = pd.to_numeric(rows.landmark_hours, errors="raise")
    base = data/"02_raw_events"/db
    cohort = pd.read_csv(base/"cohort_summary.csv.gz", **CSV).set_index("stay_id", verify_integrity=True)
    cohort = cohort.loc[cohort.interval_status.eq("ok")].copy()
    cohort["end_minutes"] = pd.to_numeric(cohort.end_minutes, errors="raise")
    if (len(rows) != prior["windows"] or rows.duplicated(["stay_id","landmark_hours"]).any()
            or not rows.landmark_hours.isin(HOURS).all() or not rows.stay_id.isin(cohort.index).all()
            or not rows.stay_id.map(cohort.patient_id).eq(rows.patient_id).all()):
        raise ValueError(f"{db}: Stage 04b rows do not match the eligible Stage 02 stays")
    dest = staged/db
    dest.mkdir()
    inputs = {}
    if db == "mimic":
        bm, audit = mimic_measurements(base/"chartevents.csv.gz", cohort, raw["tables"]["chartevents"]["events"], size)
        audit.to_csv(dest/"bmi_unit_audit.csv", index=False)
    else:
        source = data/"01_cohorts"/"eicu_stroke_first_icu_stay.csv.gz"
        if sha(source) != raw["cohort_sha256"]:
            raise ValueError("eICU Stage 01 cohort differs from the source of Stage 02")
        admission = pd.read_csv(source, usecols=["patientunitstayid","uniquepid","admissionheight","admissionweight"],
                                **CSV).set_index("patientunitstayid", verify_integrity=True)
        admission = admission.reindex(cohort.index)
        if not admission.uniquepid.eq(cohort.patient_id).fillna(False).all():
            raise ValueError("eICU admission fields could not be linked to cohort")
        height = positive(admission.admissionheight) / 100
        weight = positive(admission.admissionweight)
        bm = pd.DataFrame({"bmi":weight/height.pow(2), "bmi_ready":0.0}, index=cohort.index)
        inputs = {"valid_admission_height":int(height.notna().sum()), "valid_admission_weight":int(weight.notna().sum())}
    age = pd.to_numeric(cohort.age.replace("", np.nan), errors="raise").astype(float)
    sex = cohort.gender.str.strip().str.casefold().map({"m":"M","male":"M","f":"F","female":"F"})
    rows["age"] = rows.stay_id.map(age)
    rows["sex"] = rows.stay_id.map(sex)
    ready = rows.stay_id.map(bm.bmi_ready)
    bmi = rows.stay_id.map(bm.bmi)
    rows["BMI"] = bmi.where(np.isfinite(bmi) & ready.le(rows.landmark_hours * 60))
    report = []
    for hour in HOURS:
        x = rows.loc[rows.landmark_hours.eq(hour)]
        values = x.BMI.dropna()
        report.append({"landmark_hours":hour, "eligible_stays":len(x), "age_n":int(x.age.notna().sum()),
                       "sex_n":int(x.sex.notna().sum()), "BMI_n":len(values),
                       "BMI_pct":100*len(values)/len(x) if len(x) else np.nan,
                       "BMI_min":values.min(), "BMI_median":values.median(), "BMI_max":values.max()})
    rows.to_csv(dest/"lab_gcs_demo_windows.csv.gz", index=False)
    coverage = pd.DataFrame(report)
    coverage.to_csv(dest/"demographics_coverage.csv", index=False)
    print(db, coverage.to_string(index=False), sep="\n", flush=True)
    return {"windows":len(rows), "input_windows_sha256":sha(src), **inputs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--database", choices=["all","eicu","mimic"], default="all")
    p.add_argument("--chunksize", type=int, default=250000)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    data = a.run_dir/"data"
    out = a.output or data/"04c_demographics_windows"
    if out.exists() or a.chunksize < 1:
        p.error("Choose a new output directory and positive chunk size.")
    paths = [data/d/f for d,f in [("02_raw_events","02_raw_event_manifest.json"),
                                   ("03a_harmonized_labs_v2","03a_manifest.json"),
                                   ("04a_lab_windows","04a_manifest.json"),("04b_gcs_windows","04b_manifest.json")]]
    raw, lab, window, gcs = [json.loads(f.read_bytes()) for f in paths]
    for f, ref in zip(paths, [lab["stage02_manifest_sha256"],window["stage03a_manifest_sha256"],
                              gcs["stage04a_manifest_sha256"]]):
        if sha(f) != ref:
            raise ValueError(f"Manifest lineage mismatch at {f}")
    manifest = {"stage04b_manifest_sha256":sha(paths[-1]),"script_sha256":sha(Path(__file__)),
                "icd_sha256":gcs["icd_sha256"],"max_icu_days":gcs["max_icu_days"],"databases":{}}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp)/"output"
        staged.mkdir()
        for db in (["mimic","eicu"] if a.database == "all" else [a.database]):
            manifest["databases"][db] = add(db,data,staged,raw["databases"][db],gcs["databases"][db],a.chunksize)
        (staged/"04c_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        staged.rename(out)


if __name__ == "__main__":
    main()
