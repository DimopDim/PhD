"""Add four as-of-landmark GCS summaries to the P6 laboratory windows."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import tempfile

import numpy as np
import pandas as pd


MIMIC = {"220739": ("gcs - eye opening", "eye", 4),
         "223900": ("gcs - verbal response", "verbal", 5),
         "223901": ("gcs - motor response", "motor", 6)}
TABLES = {"mimic": ("MIMIC-IV", "chartevents"), "eicu": ("eICU", "nursecharting")}
STATS = ["min", "median", "mean", "max"]
HOURS = list(range(3, 49, 3))
CSV = {"dtype": "string", "keep_default_na": False}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def extract(db, raw, cohort, expected, chunksize):
    label, table = TABLES[db]
    columns = ["database", "source_table", "source_itemid", "source_variable", "stay_id", "patient_id",
               "event_offset_minutes", "available_offset_minutes", "value"]
    compact = ["stay_id", "event_offset_minutes", "available_offset_minutes", "component", "value"]
    parts = []
    audit = Counter()
    for chunk in pd.read_csv(raw / db / (table + ".csv.gz"), usecols=columns, chunksize=chunksize, **CSV):
        audit["source_rows"] += len(chunk)
        if not (chunk.database.eq(label) & chunk.source_table.eq(table)).all():
            raise ValueError(f"{db}: unexpected database or source")
        name = chunk.source_variable.str.strip().str.casefold()
        if db == "mimic":
            item = chunk.source_itemid.str.strip().str.replace(r"\.0+$", "", regex=True)
            known = item.isin(MIMIC)
            exact = known & name.eq(item.map({k:v[0] for k,v in MIMIC.items()})).fillna(False)
            audit["item_label_mismatch"] += int((known & ~exact).sum())
            rows = chunk.loc[exact].copy()
            rows["component"] = item.loc[exact].map({k:v[1] for k,v in MIMIC.items()})
            maximum = item.loc[exact].map({k:v[2] for k,v in MIMIC.items()})
            minimum = 1
        else:
            rows = chunk.loc[name.eq("gcs total")].copy()
            rows["component"] = "total"
            maximum, minimum = 15, 3
        audit["mapped_rows"] += len(rows)
        if rows.empty:
            continue
        rows["value"] = pd.to_numeric(rows.value, errors="coerce").astype(float)
        valid = rows.value.between(minimum, maximum) & rows.value.mod(1).eq(0)
        audit["invalid_score"] += int((~valid).sum())
        timed = rows.available_offset_minutes.ne("")
        audit["valid_score_unknown_availability"] += int((valid & ~timed).sum())
        rows = rows.loc[valid & timed].copy()
        if rows.empty:
            continue
        end = rows.stay_id.map(cohort.end_minutes)
        for col in ("event_offset_minutes", "available_offset_minutes"):
            rows[col] = pd.to_numeric(rows[col], errors="raise").astype(float)
        if (not rows.stay_id.map(cohort.patient_id).eq(rows.patient_id).fillna(False).all()
                or not rows.event_offset_minutes.between(0, end).fillna(False).all()
                or not rows.available_offset_minutes.between(rows.event_offset_minutes, end).fillna(False).all()):
            raise ValueError(f"{db}: invalid Stage 02 timing or stay linkage")
        parts.append(rows[compact])
        audit["valid_timed_rows"] += len(rows)
    if audit["source_rows"] != expected:
        raise ValueError(f"{db}: event count differs from Stage 02")
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=compact)), dict(audit)


def scores_at(db, events, hour, eligible):
    cutoff = 60 * hour
    rows = events.loc[events.stay_id.isin(eligible) & events.available_offset_minutes.le(cutoff)]
    partial = 0
    if db == "mimic" and not rows.empty:
        # Recompute at each cutoff so later records cannot revise earlier predictions.
        component = rows.groupby(["stay_id", "event_offset_minutes", "component"]).value.median().unstack()
        complete = component.reindex(columns=["eye", "verbal", "motor"]).dropna()
        partial = len(component) - len(complete)
        values = complete.sum(axis=1).rename("value").reset_index()
    else:
        values = rows
    if values.empty:
        summary = pd.DataFrame(index=pd.Index([], name="stay_id"), columns=STATS, dtype=float)
    else:
        summary = values.groupby("stay_id").value.agg(STATS)
    return summary.add_prefix("GCS_"), len(values), partial


def process(db, raw, previous, dest, raw_info, window_info, chunksize):
    cohort = pd.read_csv(raw / db / "cohort_summary.csv.gz", **CSV).set_index("stay_id", verify_integrity=True)
    cohort = cohort.loc[cohort.interval_status.eq("ok")].copy()
    cohort["end_minutes"] = pd.to_numeric(cohort.end_minutes, errors="raise").astype(float)
    path = previous / db / "lab_windows.csv.gz"
    windows = pd.read_csv(path, **CSV)
    windows["landmark_hours"] = pd.to_numeric(windows.landmark_hours, errors="raise")
    if (len(windows) != window_info["windows"] or len(cohort) != window_info["valid_intervals"]
            or windows.duplicated(["stay_id","landmark_hours"]).any()
            or not windows.landmark_hours.isin(HOURS).all()
            or not windows.stay_id.isin(cohort.index).all()
            or not windows.stay_id.map(cohort.patient_id).eq(windows.patient_id).all()):
        raise ValueError(f"{db}: invalid Stage 04a rows")
    expected = raw_info["tables"][TABLES[db][1]]["events"]
    events, audit = extract(db, raw, cohort, expected, chunksize)
    coverage = []
    names = ["GCS_" + s for s in STATS]
    for name in names:
        windows[name] = np.nan
    dest.mkdir()
    for hour in HOURS:
        mask = windows.landmark_hours.eq(hour)
        ids = windows.loc[mask, "stay_id"]
        summary, n, partial = scores_at(db, events, hour, ids)
        windows.loc[mask, names] = summary.reindex(ids)[names].to_numpy(dtype=float)
        count = len(summary)
        coverage.append({"landmark_hours":hour, "eligible_stays":len(ids), "GCS_n":count,
                         "GCS_pct":100*count/len(ids) if len(ids) else np.nan, "score_observations":n,
                         "incomplete_mimic_timestamps":partial if db == "mimic" else None})
    windows.to_csv(dest/"lab_gcs_windows.csv.gz", index=False)
    report = pd.DataFrame(coverage)
    report.to_csv(dest/"gcs_coverage.csv", index=False)
    print(db, report[["landmark_hours","eligible_stays","GCS_n","GCS_pct"]].to_string(index=False), sep="\n")
    return {"windows":len(windows), "source_audit":audit, "lab_windows_sha256":digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--database", choices=["all","mimic","eicu"], default="all")
    parser.add_argument("--chunksize", type=int, default=250000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = args.run_dir / "data"
    raw, labs, previous = data/"02_raw_events", data/"03a_harmonized_labs_v2", data/"04a_lab_windows"
    p2, p3, p4 = raw/"02_raw_event_manifest.json", labs/"03a_manifest.json", previous/"04a_manifest.json"
    second, third, fourth = [json.loads(p.read_bytes()) for p in (p2,p3,p4)]
    if (digest(p2) != third["stage02_manifest_sha256"] or digest(p3) != fourth["stage03a_manifest_sha256"]
            or fourth["landmarks_hours"] != HOURS):
        raise ValueError("Stage 02 and 04a must come from the same run with 16 three-hour landmarks")
    out = args.output or data/"04b_gcs_windows"
    if out.exists() or args.chunksize < 1:
        parser.error("Choose a new output directory and a positive chunk size.")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"stage04a_manifest_sha256":digest(p4), "script_sha256":digest(Path(__file__)),
                "icd_sha256":fourth["icd_sha256"], "max_icu_days":fourth["max_icu_days"], "databases":{}}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp)/"windows"
        staged.mkdir()
        for db in (list(TABLES) if args.database == "all" else [args.database]):
            manifest["databases"][db] = process(db,raw,previous,staged/db,second["databases"][db],
                                                 fourth["databases"][db],args.chunksize)
        (staged/"04b_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        staged.rename(out)


if __name__ == "__main__":
    main()
