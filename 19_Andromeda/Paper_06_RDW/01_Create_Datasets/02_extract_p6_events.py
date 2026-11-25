"""Extract numeric P6 observations from the Stage 01 index stays."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


ROOT = Path("/home/ddimopoulos/Datasets/00_Datasets")
HORIZON = 48 * 60
OUTPUT = ["database", "patient_id", "stay_id", "source_table", "source_variable",
          "source_itemid", "event_offset_minutes", "event_offset_hours",
          "available_offset_minutes", "time_basis", "value", "unit", "unit_interface",
          "source_label"]

# (measurement time, recorded time, variable, value, item identifier, unit)
EICU_LONG = {
    "lab": ("labresultoffset", "labresultrevisedoffset", "labname", "labresult",
            "labtypeid", "labmeasurenamesystem"),
    "customlab": ("labotheroffset", None, "labothername", "labotherresult",
                  "labothertypeid", None),
    "nursecharting": ("nursingchartoffset", "nursingchartentryoffset",
                     "nursingchartcelltypevalname", "nursingchartvalue", None, None),
}
VITALS = {
    "vitalperiodic": ["temperature", "sao2", "heartrate", "respiration", "cvp",
                      "etco2", "systemicsystolic", "systemicdiastolic", "systemicmean",
                      "pasystolic", "padiastolic", "pamean", "st1", "st2", "st3", "icp"],
    "vitalaperiodic": ["noninvasivesystolic", "noninvasivediastolic", "noninvasivemean",
                       "paop", "cardiacoutput", "cardiacinput", "svr", "svri", "pvr", "pvri"],
}


def locate(root, name):
    files = {p.name.lower(): p for p in root.iterdir() if p.is_file()}
    for ext in (".csv.gz", ".csv", ".parquet"):
        if name.lower() + ext in files:
            return files[name.lower() + ext]
    raise FileNotFoundError(f"Missing input table: {root / name}")


def columns(path):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile
        return ParquetFile(path).schema_arrow.names
    return list(pd.read_csv(path, nrows=0).columns)


def batches(path, names, size):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile
        for batch in ParquetFile(path).iter_batches(batch_size=size, columns=names):
            yield batch.to_pandas().astype("string")
    else:
        yield from pd.read_csv(path, usecols=names, chunksize=size, dtype="string",
                               keep_default_na=False, na_values=[""])


def small(path, names):
    frames = list(batches(path, names, 250_000))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=names)


def dates(series):
    return pd.to_datetime(series, format="mixed", errors="coerce")


def numeric(series):
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    return values.where(np.isfinite(values))


def minutes(series, admission):
    return (dates(series) - admission).dt.total_seconds() / 60


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def index_table(db, root, path):
    frame = small(path, columns(path))
    pid, sid = ("subject_id", "stay_id") if db == "mimic" else ("uniquepid", "patientunitstayid")
    for key in (pid, sid):
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"{path}: expected one row per {key}")
    frame["patient_id"] = frame[pid]
    frame["stay_id"] = frame[sid]
    if db == "mimic":
        frame["intime"] = dates(frame["intime"])
        admissions = locate(root / "hosp", "admissions")
        extra = small(admissions, ["subject_id", "hadm_id", "dischtime", "deathtime"])
        frame = frame.merge(extra, on=["subject_id", "hadm_id"], how="left",
                            validate="one_to_one", sort=False)
        patients = small(locate(root / "hosp", "patients"), ["subject_id", "anchor_age", "anchor_year", "gender"])
        frame = frame.merge(patients, on="subject_id", how="left", validate="one_to_one", sort=False)
        frame["age"] = (numeric(frame["anchor_age"]) + frame["intime"].dt.year - numeric(frame["anchor_year"])).clip(upper=91)
        end = minutes(frame["outtime"], frame["intime"])
        optional = {field: minutes(frame[field], frame["intime"]) for field in ("dischtime", "deathtime")}
    else:
        end = numeric(frame["unitdischargeoffset"])
        optional = {field: numeric(frame[field]) for field in ("hospitaldischargeoffset",) if field in frame}
        frame["age"] = numeric(frame["age"].str.strip().replace({"> 89": "90", ">89": "90"}))
    # First reason per stay. A missing optional timestamp supplies no earlier bound.
    status = pd.Series("ok", index=frame.index, dtype="string")
    status.loc[end.isna()] = "invalid_icu_exit"
    status.loc[end.le(0)] = "nonpositive_icu_duration"
    if db == "mimic":
        status.loc[frame["intime"].isna()] = "invalid_icu_admission"
    for field, offset in optional.items():
        supplied = frame[field].str.strip().fillna("").ne("")
        status.loc[status.eq("ok") & supplied & offset.isna()] = "invalid_" + field
        status.loc[status.eq("ok") & offset.lt(0)] = field + "_before_icu"
        end = end.where(~offset.lt(end), offset)
    frame["interval_status"] = status
    frame["end_minutes"] = end.clip(upper=HORIZON).where(status.eq("ok"))
    return frame


def finalize(rows, db, table):
    rows = rows.copy()
    rows["value"] = numeric(rows["value"])
    keep = rows["value"].notna() & rows["source_variable"].notna()
    rows = rows.loc[keep].copy()
    rows["database"] = "MIMIC-IV" if db == "mimic" else "eICU"
    rows["source_table"] = table
    rows["event_offset_hours"] = rows["event_offset_minutes"] / 60
    return rows[OUTPUT]


def time_filter(rows, observed, recorded, field, stats):
    keep = observed.between(0, rows["end_minutes"])
    stats["outside_or_unknown_observation_time"] += int((~keep.fillna(False)).sum())
    rows = rows.loc[keep.fillna(False)].copy()
    observed = observed.loc[rows.index]
    rows["event_offset_minutes"] = observed
    if field:
        recorded = recorded.loc[rows.index]
        rows["time_basis"] = np.where(recorded.isna(), "unknown", field)
        # A final revised value is not available before both its draw and recorded time.
        available = observed.where(observed.ge(recorded), recorded).where(recorded.notna())
    else:
        rows["time_basis"] = "observation_proxy"
        available = observed
    late = available.gt(rows["end_minutes"]).fillna(False)
    stats["recorded_after_observation_end"] += int(late.sum())
    rows["available_offset_minutes"] = available
    return rows.loc[~late].copy()


def extract(db, table, root, cohort, out, size):
    is_mimic = db == "mimic"
    group = "icu" if table == "chartevents" else "hosp"
    path = locate(root / group if is_mimic else root, table)
    header = columns(path)
    wide = table in VITALS
    keys = ["patientunitstayid"]
    meta = ["patient_id", "stay_id", "end_minutes"]
    if is_mimic:
        keys = ["subject_id", "hadm_id"] + (["stay_id"] if group == "icu" else [])
        meta += ["intime"]
        names = keys + ["itemid", "valueuom", "charttime", "storetime", "valuenum"]
        dictionary = locate(root / group, "d_items" if group == "icu" else "d_labitems")
        fields = ["itemid", "label"] + (["unitname"] if group == "icu" else [])
        labels = small(dictionary, fields).set_index("itemid")
        if not labels.index.is_unique:
            raise ValueError(f"Duplicate itemid in {dictionary}")
    elif wide:
        value_cols = [v for v in VITALS[table] if v in header]
        if not value_cols:
            raise ValueError(f"{path}: no recognized vital measurements")
        names = keys + ["observationoffset"] + value_cols
    else:
        clock, record, label, value, item, unit = EICU_LONG[table]
        names = keys + [x for x in (clock, record, label, value, item, unit) if x]
        names += [x for x in ("labmeasurenameinterface", "nursingchartcelltypevallabel") if x in header]
    lookup = cohort.loc[cohort["end_minutes"].notna(), list(dict.fromkeys(keys + meta))]
    ids = set(lookup[keys[0]])
    seen = set()
    stats = Counter(scanned_rows=0, selected_source_rows=0, events=0, unknown_availability_events=0)
    with gzip.open(out / (table + ".csv.gz"), "wt", encoding="utf-8", newline="", compresslevel=3) as stream:
        pd.DataFrame(columns=OUTPUT).to_csv(stream, index=False)
        for chunk in batches(path, names, size):
            stats["scanned_rows"] += len(chunk)
            chunk = chunk.loc[chunk[keys[0]].isin(ids)]
            if chunk.empty:
                continue
            rows = chunk.merge(lookup, on=keys, how="inner", validate="many_to_one")
            stats["selected_source_rows"] += len(rows)
            if is_mimic:
                rows = time_filter(rows, minutes(rows["charttime"], rows["intime"]),
                                   minutes(rows["storetime"], rows["intime"]), "storetime", stats)
                rows["source_itemid"] = rows["itemid"]
                rows["source_variable"] = rows["itemid"].map(labels["label"]).fillna("itemid_" + rows["itemid"])
                rows["unit"] = rows["valueuom"]
                if group == "icu":
                    rows["unit"] = rows["unit"].fillna(rows["itemid"].map(labels["unitname"]))
                rows["value"] = rows["valuenum"]
            elif wide:
                rows = time_filter(rows, numeric(rows["observationoffset"]), None, None, stats)
                rows = rows.melt(id_vars=["patient_id", "stay_id", "event_offset_minutes",
                                         "available_offset_minutes", "time_basis"], value_vars=value_cols,
                                 var_name="source_variable", value_name="value").dropna(subset=["value"])
                rows["source_itemid"] = rows["unit"] = ""
            else:
                rows = time_filter(rows, numeric(rows[clock]), numeric(rows[record]) if record else None,
                                   record, stats)
                rows["source_variable"] = rows[label]
                rows["value"] = rows[value]
                rows["source_itemid"] = rows[item] if item else ""
                rows["unit"] = rows[unit] if unit else ""
            rows["unit_interface"] = rows.get("labmeasurenameinterface", "")
            rows["source_label"] = rows.get("nursingchartcelltypevallabel", "")
            result = finalize(rows, db, table)
            result.to_csv(stream, index=False, header=False)
            seen.update(result["stay_id"].unique())
            stats["events"] += len(result)
            stats["unknown_availability_events"] += int(result["available_offset_minutes"].isna().sum())
    return {**stats, "stays_with_events": len(seen), "cohort_stays": len(cohort)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--database", choices=("all", "mimic", "eicu"), default="all")
    parser.add_argument("--mimic-root", type=Path, default=ROOT / "mimic-iv-3_1")
    parser.add_argument("--eicu-root", type=Path, default=ROOT / "eicu-2_0")
    parser.add_argument("--chunksize", type=int, default=250000)
    args = parser.parse_args()
    if int(pd.__version__.split(".")[0]) < 2:
        parser.error(f"pandas >= 2 is required for mixed timestamp parsing (found {pd.__version__}).")
    if args.output.exists() or args.chunksize < 1:
        parser.error("Choose a new output directory and a positive chunk size.")
    stage1 = args.cohort_dir / "01_cohort_manifest.json"
    info = json.loads(stage1.read_bytes())
    if digest(args.cohort_dir / "icd_codes_used.json") != info["icd_sha256"]:
        raise ValueError("Stage 01 ICD file does not match its manifest.")
    manifest = {"stage01_manifest_sha256": digest(stage1), "icd_sha256": info["icd_sha256"],
                "max_icu_days": info["max_icu_days"], "horizon_hours": 48,
                "script_sha256": digest(Path(__file__)), "databases": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "events"
        for db, root in (("mimic", args.mimic_root), ("eicu", args.eicu_root)):
            if args.database not in (db, "all"):
                continue
            out = staged / db
            out.mkdir(parents=True)
            path = locate(args.cohort_dir, db + "_stroke_first_icu_stay")
            cohort = index_table(db, root, path)
            if len(cohort) != info["databases"][db]["included_patients"]:
                raise ValueError(f"{db}: patient count differs from Stage 01 manifest")
            cohort[["patient_id", "stay_id", "age", "gender", "end_minutes", "interval_status", "in_hospital_mortality"]].to_csv(
                out / "cohort_summary.csv.gz", index=False)
            reasons = {str(k): int(v) for k, v in cohort["interval_status"].value_counts().items()}
            print(f"{db}: observation interval status: {reasons}", flush=True)
            stats = {"cohort_sha256": digest(path), "included_patients": len(cohort),
                     "stays_without_observation_interval": int(cohort["end_minutes"].isna().sum()),
                     "interval_status_counts": reasons, "tables": {}}
            for table in (["chartevents", "labevents"] if db == "mimic" else [*EICU_LONG, *VITALS]):
                counts = extract(db, table, root, cohort, out, args.chunksize)
                stats["tables"][table] = counts
                print(f"{db}/{table}: {counts['events']} events for {counts['stays_with_events']}/{len(cohort)} stays", flush=True)
            manifest["databases"][db] = stats
        (staged / "02_raw_event_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staged.rename(args.output)


if __name__ == "__main__":
    main()
