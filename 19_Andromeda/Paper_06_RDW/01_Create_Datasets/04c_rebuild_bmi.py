"""Rebuild P6 demographics with landmark-specific admission and daily-weight BMI."""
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
    "224639": ("daily_weight", 0, {"kg", "kgs", "kilogram", "kilograms"}, 1.0),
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


def table_chunks(folder, name, columns, size):
    for suffix in [".csv.gz", ".csv", ".parquet"]:
        path = folder / (name + suffix)
        if path.is_file():
            if suffix == ".parquet":
                from pyarrow.parquet import ParquetFile
                for batch in ParquetFile(path).iter_batches(columns=columns, batch_size=size):
                    yield batch.to_pandas().astype("string").fillna("")
            else:
                yield from pd.read_csv(path, usecols=columns, chunksize=size, **CSV)
            return
    raise FileNotFoundError(folder / (name + ".csv.gz"))


def small_table(folder, name, columns):
    return pd.concat(table_chunks(folder, name, columns, 250000), ignore_index=True)


def mimic_measurements(root, source, cohort, size, include_pre, full_height):
    keys = ["stay_id", "subject_id", "hadm_id"]
    refs = pd.read_csv(source, usecols=keys + ["intime"] + (["outtime"] if full_height else []), **CSV)
    refs = refs.set_index("stay_id", verify_integrity=True).loc[cohort.index].copy()
    if not refs.subject_id.eq(cohort.patient_id).all():
        raise ValueError("MIMIC patient linkage mismatch")
    refs["end"] = cohort.end_minutes
    refs["intime"] = pd.to_datetime(refs.intime, errors="raise")
    if full_height:
        discharge = pd.to_datetime(refs.outtime, format="mixed", errors="raise")
        refs["stay_end"] = (discharge - refs.intime).dt.total_seconds() / 60
        if refs.stay_end.isna().any() or refs.stay_end.lt(0).any():
            raise ValueError("Missing or invalid ICU discharge for full-stay height")
    if include_pre:
        adm = small_table(root/"hosp", "admissions", ["subject_id", "hadm_id", "admittime"])
        refs = refs.join(adm.set_index(["subject_id","hadm_id"], verify_integrity=True),
                         on=["subject_id","hadm_id"], validate="many_to_one")
        admit = pd.to_datetime(refs.admittime, errors="coerce")
        refs["earliest"] = ((admit - refs.intime).dt.total_seconds()/60).fillna(0).clip(upper=0)
    else:
        refs["earliest"] = 0.0
    d = small_table(root/"icu", "d_items", ["itemid","label","unitname"]).set_index("itemid", verify_integrity=True)
    labels = {"226512":"admission weight (kg)", "226531":"admission weight (lbs.)",
              "226707":"height", "226730":"height (cm)", "224639":"daily weight"}
    for item, label in labels.items():
        if d.at[item, "label"].strip().casefold() != label:
            raise ValueError(f"Unexpected MIMIC d_items label for {item}")
    missing = {"", "none", "nan", "null", "<na>"}
    events, counts = [], []
    cols = keys + ["itemid","valueuom","valuenum","charttime","storetime"]
    for chunk in table_chunks(root/"icu", "chartevents", cols, size):
        matched = chunk.itemid.isin(ITEMS) & chunk.stay_id.isin(refs.index)
        x = chunk.loc[matched].join(refs, on="stay_id", rsuffix="_index")
        if x.empty:
            continue
        for item, g in x.groupby("itemid"):
            g = g.copy()
            kind, priority, units, factor = ITEMS[item]
            unit = g.valueuom.str.strip().str.casefold()
            dict_unit = d.at[item,"unitname"].strip().casefold()
            resolved = unit.mask(unit.isin(missing), dict_unit)
            by_label = resolved.isin(missing) & (item == "226531")
            unit_ok = resolved.isin(units) | by_label
            g["unit_source"] = np.select([by_label.to_numpy(dtype=bool), unit.isin(missing).to_numpy(dtype=bool)],
                                          ["item_label", "dictionary_unit"], default="event")
            g["value"] = positive(g.valuenum) * factor
            for src, dest in [("charttime","time"), ("storetime","stored")]:
                stamp = pd.to_datetime(g[src], format="mixed", errors="coerce")
                g[dest] = (stamp - g.intime).dt.total_seconds()/60
            g["ready"] = g[["time","stored"]].max(axis=1, skipna=False)
            g["period"] = np.where(g.time.lt(0), "pre_ICU", "ICU")
            earliest = 0.0 if kind == "daily_weight" else g.earliest
            end = g.end
            invalid = g.value.isna()
            if full_height and kind == "height":
                earliest, end = 0.0, g.stay_end
                invalid = ~g.value.between(1.0, 2.5)
            conditions = [g.subject_id.ne(g.subject_id_index) | g.hadm_id.ne(g.hadm_id_index),
                 g.time.isna(), g.time.lt(earliest), g.time.gt(end), g.ready.isna(),
                 g.ready.gt(end), ~unit_ok, invalid]
            g["decision"] = np.select(
                [c.to_numpy(dtype=bool, na_value=False) for c in conditions],
                ["linkage_mismatch","unknown_charttime","before_start","after_end",
                 "unknown_storetime","recorded_after_end","unexpected_unit","invalid_value"],
                default="accepted")
            audit_keys = ["itemid","valueuom","unit_source","period","decision"]
            counts.append(g.groupby(audit_keys).size().rename("events").reset_index())
            g = g.loc[g.decision.eq("accepted")].copy()
            g["kind"], g["priority"] = kind, priority
            events.append(g[["stay_id","kind","ready","time","priority","value"]])
    audit_cols = ["itemid","valueuom","unit_source","period","decision","events"]
    audit = (pd.concat(counts).groupby(audit_cols[:-1], as_index=False).events.sum()
             if counts else pd.DataFrame(columns=audit_cols))
    measurements = pd.DataFrame(index=cohort.index, dtype=float,
                                columns=["height_m", "weight_kg", "height_ready", "weight_ready"])
    daily = pd.DataFrame(columns=["stay_id", "weight_kg", "weight_ready", "weight_chart_min"])
    if any(not part.empty for part in events):
        obs = pd.concat(events, ignore_index=True)
        by = ["stay_id", "kind", "ready", "time", "priority"]
        ordered = obs.groupby(by, as_index=False).value.median().sort_values(by)
        first = ordered.drop_duplicates(["stay_id", "kind"])
        for kind, col in [("height", "height_m"), ("weight", "weight_kg")]:
            selected = first.loc[first.kind.eq(kind)].set_index("stay_id")
            measurements[col] = selected.value
            measurements[kind+"_ready"] = selected.ready
        daily = ordered.loc[ordered.kind.eq("daily_weight"), ["stay_id", "value", "ready", "time"]].rename(
            columns={"value": "weight_kg", "ready": "weight_ready", "time": "weight_chart_min"})
    measurements["bmi_ready"] = measurements[["height_ready", "weight_ready"]].max(axis=1, skipna=False)
    if full_height:
        measurements["height_last_ready"] = np.nan
        if any(not part.empty for part in events):
            heights = obs.loc[obs.kind.eq("height")].groupby("stay_id")
            measurements["height_m"] = heights.value.median()
            measurements["height_last_ready"] = heights.ready.max()
        measurements["bmi_ready"] = measurements.weight_ready
    return measurements, daily, audit


def screen_bmi(measurements, minimum, maximum):
    raw = measurements.weight_kg / measurements.height_m.pow(2)
    measurements["bmi_raw"] = raw
    measurements["bmi"] = raw.where(raw.between(minimum, maximum))
    return measurements.loc[raw.notna() & measurements.bmi.isna()].copy()


def bmi_at_landmark(rows, measurements):
    cutoff = rows.landmark_hours * 60
    return rows.stay_id.map(measurements.bmi).where(rows.stay_id.map(measurements.bmi_ready).le(cutoff))


def add(db, data, staged, raw, prior, args):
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
        source = data/"01_cohorts"/"mimic_stroke_first_icu_stay.csv.gz"
        if sha(source) != raw["cohort_sha256"]:
            raise ValueError("MIMIC Stage 01 cohort differs from the source of Stage 02")
        bm, daily, audit = mimic_measurements(args.mimic_root, source, cohort, args.chunksize, args.include_pre_icu,
                                             args.full_stay_height)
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
        bm = pd.DataFrame({"height_m":height, "weight_kg":weight, "bmi_ready":0.0}, index=cohort.index)
        bm[["admissionheight","admissionweight"]] = admission[["admissionheight","admissionweight"]]
        inputs = {"valid_admission_height":int(height.notna().sum()), "valid_admission_weight":int(weight.notna().sum())}
    review = screen_bmi(bm, args.bmi_min, args.bmi_max).assign(weight_source="admission")
    age = pd.to_numeric(cohort.age.replace("", np.nan), errors="raise").astype(float)
    sex = cohort.gender.str.strip().str.casefold().map({"m":"M","male":"M","f":"F","female":"F"})
    rows["age"] = rows.stay_id.map(age)
    rows["sex"] = rows.stay_id.map(sex)
    admission_bmi = bmi_at_landmark(rows, bm)
    rows["BMI"] = admission_bmi
    if db == "mimic":
        cutoff = rows.landmark_hours * 60
        first_daily_time = daily.groupby("stay_id").weight_ready.min()
        daily = daily.set_index("stay_id").join(bm[["height_m", "height_ready"]], how="left", sort=False)
        daily["bmi_ready"] = daily[["height_ready", "weight_ready"]].max(axis=1, skipna=False)
        if args.full_stay_height:
            daily["bmi_ready"] = daily.weight_ready
        daily_review = screen_bmi(daily, args.bmi_min, args.bmi_max).assign(weight_source="daily")
        review = pd.concat([review, daily_review])
        # Keep the first daily weight giving an in-range BMI. Waiting for height can tie BMI-ready times.
        valid_daily = daily.dropna(subset=["bmi"]).sort_values(["bmi_ready", "weight_ready", "weight_chart_min"])
        first_daily = valid_daily.loc[~valid_daily.index.duplicated()]
        rows["BMI"] = admission_bmi.fillna(bmi_at_landmark(rows, first_daily))
        counts = pd.DataFrame({
            "height_n": rows.stay_id.map(bm.height_ready).le(cutoff),
            "admission_weight_n": rows.stay_id.map(bm.weight_ready).le(cutoff),
            "daily_weight_n": rows.stay_id.map(first_daily_time).le(cutoff),
            "BMI_admission_n": admission_bmi.notna(),
            "BMI_added_daily_n": rows.BMI.notna() & admission_bmi.isna(),
        }).groupby(rows.landmark_hours).sum().reindex(HOURS, fill_value=0).astype(int)
        if args.full_stay_height:
            extra = pd.DataFrame({
                "height_full_stay_n": rows.stay_id.map(bm.height_m).notna(),
                "BMI_first_height_after_landmark_n": rows.BMI.notna() & rows.stay_id.map(bm.height_ready).gt(cutoff),
                "BMI_any_height_after_landmark_n": rows.BMI.notna() & rows.stay_id.map(bm.height_last_ready).gt(cutoff),
            }).groupby(rows.landmark_hours).sum().reindex(HOURS, fill_value=0).astype(int)
            counts = counts.join(extra)
    review.to_csv(dest/"bmi_for_review_local.csv", index=True, index_label="stay_id")
    inputs["stays_with_BMI_for_review"] = int(review.index.nunique())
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
    if db == "mimic":
        coverage = coverage.join(counts, on="landmark_hours", validate="one_to_one")
    coverage.to_csv(dest/"demographics_coverage.csv", index=False)
    print(db, coverage.to_string(index=False), sep="\n", flush=True)
    return {"windows":len(rows), "input_windows_sha256":sha(src), **inputs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--database", choices=["all","eicu","mimic"], default="all")
    p.add_argument("--chunksize", type=int, default=250000)
    p.add_argument("--output", type=Path)
    p.add_argument("--mimic-root", type=Path)
    p.add_argument("--full-stay-height", action="store_true",
                   help="For MIMIC, use retrospective median height (100-250 cm) from ICU admission to discharge.")
    p.add_argument("--include-pre-icu", action="store_true",
                   help="Allow admission anthropometry charted before ICU within the index hospitalization.")
    p.add_argument("--bmi-min", type=float, default=10.0)
    p.add_argument("--bmi-max", type=float, default=100.0)
    a = p.parse_args()
    if a.database != "eicu" and a.mimic_root is None:
        p.error("--mimic-root is required when processing MIMIC")
    if not (0 < a.bmi_min < a.bmi_max and np.isfinite(a.bmi_max)):
        p.error("Invalid BMI review limits")
    data = a.run_dir/"data"
    out = a.output or data/("04c_demographics_windows_v3_pre_icu" if a.include_pre_icu else "04c_demographics_windows_v3")
    if a.full_stay_height and not a.output:
        out = out.with_name(out.name + "_full_stay_height")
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
    manifest.update({"include_pre_icu_mimic":a.include_pre_icu, "bmi_range":[a.bmi_min,a.bmi_max],
                     "mimic_daily_weight_fallback_itemid":"224639",
                     "mimic_full_stay_median_height":a.full_stay_height,
                     "mimic_weight_rule":"Prefer available in-range admission BMI at each landmark, "
                                         "otherwise use the first available in-range ICU daily-weight BMI.",
                     "eicu_admission_fields_assumed_available_at_minute":0})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp)/"output"
        staged.mkdir()
        for db in (["mimic","eicu"] if a.database == "all" else [a.database]):
            manifest["databases"][db] = add(db,data,staged,raw["databases"][db],gcs["databases"][db],a)
        (staged/"04c_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        staged.rename(out)


if __name__ == "__main__":
    main()
