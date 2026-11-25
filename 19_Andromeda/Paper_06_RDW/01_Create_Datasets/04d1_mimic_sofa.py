"""P6 stage 04d1: attach the MIMIC first-day SOFA to eligible 24-48 h landmarks."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def find_export():
    names = {"first_day_sofa.csv", "first_day_sofa.csv.gz", "first_day_sofa.parquet"}
    hits = []
    for folder, directories, files in os.walk(Path.home()):
        directories[:] = [name for name in directories if not name.startswith(".")
                          and name not in {"node_modules", "__pycache__", "envs", "pkgs"}]
        hits.extend(Path(folder) / name for name in files if name.lower() in names)
    if len(hits) != 1:
        raise ValueError("Specify --first-day-sofa with the original first_day_sofa export. "
                         f"Found {len(hits)} candidates: {hits}")
    return hits[0]


def attach(rows, cohort, source):
    if "SOFA" in rows or rows.duplicated(["stay_id", "landmark_hours"]).any():
        raise ValueError("Existing SOFA or duplicate landmark rows")
    hours = pd.to_numeric(rows.landmark_hours, errors="raise")
    if not hours.isin(range(3, 49, 3)).all():
        raise ValueError("Invalid P6 landmark")
    cohort = cohort.set_index("stay_id", verify_integrity=True)
    if not rows.stay_id.map(cohort.subject_id).eq(rows.patient_id).fillna(False).all():
        raise ValueError("Stage 04c patient/stay linkage mismatch")
    matched = source.loc[source.stay_id.isin(rows.stay_id)].copy()
    if len(rows) and matched.empty:
        raise ValueError("No matching stay_id in the first-day SOFA export")
    for key in ("subject_id", "hadm_id"):
        if key in matched and not matched[key].eq(matched.stay_id.map(cohort[key])).fillna(False).all():
            raise ValueError(f"SOFA {key} disagrees with Stage 01")
    score = pd.to_numeric(matched.sofa, errors="raise")
    present = score.dropna()
    if not (present.between(0, 24) & present.mod(1).eq(0)).all():
        raise ValueError("Expected integer SOFA values between 0 and 24")
    by_stay = score.groupby(matched.stay_id)
    rows["SOFA"] = rows.stay_id.map(by_stay.max()).where(hours.ge(24)).astype("Int64")
    coverage = rows.groupby(hours).SOFA.agg(eligible_stays="size", SOFA_n="count").reindex(range(3, 49, 3), fill_value=0)
    coverage["SOFA_pct"] = coverage.SOFA_n.div(coverage.eligible_stays.where(coverage.eligible_stays.gt(0))).mul(100)
    audit = {"source_matched_rows": len(matched), "matched_stays": by_stay.ngroups,
             "stays_with_multiple_distinct_scores": int(by_stay.nunique().gt(1).sum())}
    return coverage, audit


def read_export(path, native, ids, allow_hourly):
    parquet = path.suffix.lower() == ".parquet"
    if parquet:
        import pyarrow.parquet as pq
        table = pq.ParquetFile(path)
        header = table.schema_arrow.names
    else:
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
            line = f.readline()
        sep = csv.Sniffer().sniff(line, delimiters=",;\t|").delimiter if any(c in line for c in ",;\t|") else ","
        header = next(csv.reader([line], delimiter=sep))
    names = {c.strip().lower(): c for c in header}
    hourly = bool({"hr", "endtime", "starttime", "sofa_24hours"} & names.keys())
    required = {"stay_id", "endtime", "sofa_24hours"} if hourly else {"stay_id", "sofa"}
    if not required <= names.keys() or len(names) != len(header):
        raise ValueError(f"Unsupported SOFA schema. Header: {header}. Expected: {sorted(required)}")
    if hourly and not allow_hourly:
        raise ValueError("Hourly export detected. Use --hourly-at-24h to select the rolling 24-hour score.")
    cols = [names[k] for k in sorted(required | ({"subject_id", "hadm_id"} & names.keys()))]
    chunks = (b.to_pandas().astype("string") for b in table.iter_batches(columns=cols)) if parquet else pd.read_csv(
        path, sep=sep, encoding="utf-8-sig", dtype="string", usecols=cols, chunksize=250000)
    if hourly:
        times = pd.read_csv(native, usecols=["stay_id", "intime"], dtype="string").set_index("stay_id")
        cutoff = pd.to_datetime(times.intime) + pd.Timedelta(hours=24)
    parts = []
    for chunk in chunks:
        chunk.columns = chunk.columns.str.strip().str.lower()
        chunk = chunk.loc[chunk.stay_id.isin(ids)].copy()
        if hourly and not chunk.empty:
            end = pd.to_datetime(chunk.endtime, errors="raise")
            lag = chunk.stay_id.map(cutoff) - end
            chunk = chunk.loc[lag.ge(pd.Timedelta(0)) & lag.lt(pd.Timedelta(hours=1))].copy()
            chunk["endtime"] = end.loc[chunk.index]
        if not chunk.empty:
            parts.append(chunk)
    if not parts:
        raise ValueError(f"No eligible SOFA rows for cohort and selected time window. Header: {header}")
    source = pd.concat(parts, ignore_index=True)
    if hourly:
        last = source.groupby("stay_id").endtime.transform("max")
        source = source.loc[source.endtime.eq(last)].rename(columns={"sofa_24hours":"sofa"})
        if source.groupby("stay_id").sofa.nunique().gt(1).any():
            raise ValueError("Conflicting hourly SOFA scores at the selected endtime")
    return source, ("rolling_24h_last_completed_hour" if hourly else "first_day_sofa")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage04c-dir", type=Path, help="Override full-stay-height Stage 04c input directory")
    parser.add_argument("--first-day-sofa", type=Path, help="MIMIC first-day export; otherwise locate a unique named export under HOME")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hourly-at-24h", action="store_true", help="Allow rolling SOFA from the last completed hour at 24h")
    args = parser.parse_args()
    data = args.run_dir / "data"
    stage = args.stage04c_dir or data / "04c_demographics_windows_v3_full_stay_height"
    output = args.output or data / "04d1_mimic_sofa"
    if output.exists():
        parser.error(f"Output already exists: {output}")
    prior = stage / "04c_manifest.json"
    meta = json.loads(prior.read_bytes())
    if digest(data/"04b_gcs_windows"/"04b_manifest.json") != meta["stage04b_manifest_sha256"]:
        raise ValueError("Stage 04c belongs to another Stage 04b run")
    windows = stage/"mimic"/"lab_gcs_demo_windows.csv.gz"
    rows = pd.read_csv(windows, dtype="string", keep_default_na=False)
    prior_rows = data/"04b_gcs_windows"/"mimic"/"lab_gcs_windows.csv.gz"
    record = meta["databases"]["mimic"]
    if len(rows) != record["windows"] or digest(prior_rows) != record["input_windows_sha256"]:
        raise ValueError("Stage 04c row count or upstream digest mismatch")
    keys = ["stay_id", "patient_id", "landmark_hours"]
    expected = pd.read_csv(prior_rows, dtype="string", usecols=keys, keep_default_na=False)
    if not rows[keys].equals(expected[keys]):
        raise ValueError("Stage 04c landmark keys differ from Stage 04b")
    native = data/"01_cohorts"/"mimic_stroke_first_icu_stay.csv.gz"
    raw = json.loads((data/"02_raw_events"/"02_raw_event_manifest.json").read_bytes())
    if digest(native) != raw["databases"]["mimic"]["cohort_sha256"]:
        raise ValueError("MIMIC cohort differs from Stage 02")
    cohort = pd.read_csv(native, usecols=["stay_id", "subject_id", "hadm_id"], dtype="string")
    path = args.first_day_sofa or find_export()
    source, mode = read_export(path, native, set(rows.stay_id), args.hourly_at_24h)
    coverage, audit = attach(rows, cohort, source)
    manifest = {"stage04c_manifest_sha256": digest(prior), "input_windows_sha256": digest(windows),
                "first_day_sofa_file": path.name, "source_sha256": digest(path), "script_sha256": digest(Path(__file__)),
                "source_mode": mode, "assumed_available_at_hours": 24, "windows": len(rows), **audit}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/"result"
        dest = staged/"mimic"
        dest.mkdir(parents=True)
        rows.to_csv(dest/"lab_gcs_demo_sofa_windows.csv.gz", index=False)
        coverage.to_csv(dest/"sofa_coverage.csv")
        (staged/"04d1_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    print(coverage.to_string())
    print(output)


if __name__ == "__main__":
    main()
