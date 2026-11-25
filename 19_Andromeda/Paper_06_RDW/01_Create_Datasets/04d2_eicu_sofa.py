"""P6 04d2: eICU day-one SOFA approximation, available from 24 h."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ID = "patientunitstayid"
HOURS = list(range(3, 49, 3))
APS = "pao2 fio2 vent intubated eyes verbal motor meds bilirubin creatinine urine dialysis meanbp".split()
PRED = "sicuday oobventday1 oobintubday1".split()
RESP = "respcarestatusoffset ventstartoffset ventendoffset".split()


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def table(root, name, cols, stays, audit):
    files = {p.name.lower(): p for p in root.iterdir() if p.is_file()}
    for suffix in (".csv.gz", ".csv", ".parquet"):
        path = files.get(name.lower() + suffix)
        if path:
            break
    else:
        raise FileNotFoundError(f"{name} (.csv.gz, .csv or .parquet) in {root}")
    if suffix == ".parquet":
        import pyarrow.parquet as pq
        source = pq.ParquetFile(path)
        header = source.schema_arrow.names
    else:
        header = pd.read_csv(path, nrows=0).columns
    mapping = {c.strip().lower(): c for c in header}
    columns = [mapping[c] for c in [ID, *cols]]
    if suffix == ".parquet":
        chunks = (b.to_pandas().astype("string") for b in source.iter_batches(columns=columns))
    else:
        chunks = pd.read_csv(path, usecols=columns, dtype="string", chunksize=200000)
    parts = []
    for chunk in chunks:
        chunk.columns = chunk.columns.str.strip().str.lower()
        keep = chunk.loc[chunk[ID].isin(stays)]
        if len(keep):
            parts.append(keep)
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[ID, *cols])
    audit[name] = {"file": path.name, "sha256": sha(path), "matched_rows": len(rows)}
    for c in cols:
        x = pd.to_numeric(rows[c], errors="coerce").astype(float)
        rows[c] = x.where(np.isfinite(x) & x.ne(999999))
    return rows


def increasing(x, cutoffs):
    return sum(x.ge(t).astype(float) for t in cutoffs).where(x.notna())


def decreasing(x, cutoffs):
    return sum(x.lt(t).astype(float) for t in cutoffs).where(x.notna())


def components(aps, pred, resp, platelets):
    # A recorded pre-admission ventilation start counts only with documented overlap.
    event = resp.ventstartoffset
    stop = resp.ventendoffset
    overlap = event.between(0, 1440) | (event.lt(0) & stop.ge(0))
    rc = resp.loc[resp.respcarestatusoffset.between(0, 1440) & overlap
                  & event.le(resp.respcarestatusoffset) & (stop.isna() | stop.ge(event)), ID]
    pred = pred.loc[pred.sicuday.eq(1)]
    flags = pred[["oobventday1", "oobintubday1"]].eq(1).any(axis=1)
    supported = set(rc) | set(pred.loc[flags, ID])
    support = aps[ID].isin(supported) | aps[["vent", "intubated"]].eq(1).any(axis=1)
    fio = aps.fio2.where(aps.fio2.le(1), aps.fio2 / 100)
    pf = aps.pao2.where(aps.pao2.gt(0)) / fio.where(fio.between(.21, 1))
    organ = pd.DataFrame(index=aps.index)
    # Preserve notebook convention: P/F below 200 without documented support is unscored.
    organ["resp"] = decreasing(pf, [400, 300, 200, 100]).mask(pf.lt(200) & ~support)
    gcs = (aps.eyes.where(aps.eyes.isin(range(1, 5))) + aps.verbal.where(aps.verbal.isin(range(1, 6)))
           + aps.motor.where(aps.motor.isin(range(1, 7)))).mask(aps.meds.eq(1))
    organ["cns"] = decreasing(gcs, [15, 13, 10, 6])
    organ["liver"] = increasing(aps.bilirubin.where(aps.bilirubin.ge(0)), [1.2, 2, 6, 12])
    renal = increasing(aps.creatinine.where(aps.creatinine.gt(0)), [1.2, 2, 3.5, 5])
    urine = aps.urine.where(aps.urine.ge(0))
    urine_points = pd.Series(np.nan, index=aps.index).mask(urine.lt(500), 3).mask(urine.lt(200), 4)
    organ["renal"] = pd.concat([renal, urine_points], axis=1).max(axis=1).mask(aps.dialysis.eq(1), 4)
    organ["cardio"] = decreasing(aps.meanbp.where(aps.meanbp.gt(0)), [70])
    # Avoid synthetic combinations across APACHE rows. Identical subscores may be collapsed.
    organ = organ.assign(stay_id=aps[ID]).drop_duplicates()
    if organ.stay_id.duplicated().any():
        raise ValueError("Conflicting APACHE APS component rows for a stay; inspect before aggregation.")
    organ = organ.set_index("stay_id").reindex(platelets.index)
    organ["coag"] = decreasing(platelets.where(platelets.ge(0)) / 1000, [150, 100, 50, 20])
    return organ.astype("Int64")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--eicu-root", type=Path, required=True)
    p.add_argument("--stage04c-dir", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    data = a.run_dir / "data"
    stage = a.stage04c_dir or data/"04c_demographics_windows_v3_full_stay_height"
    output = a.output or data/"04d2_eicu_sofa"
    if output.exists():
        p.error(f"Output exists: {output}")
    manifest = stage/"04c_manifest.json"
    prior = json.loads(manifest.read_bytes())
    if sha(data/"04b_gcs_windows"/"04b_manifest.json") != prior["stage04b_manifest_sha256"]:
        raise ValueError("Stage 04c/04b manifest mismatch")
    previous = data/"04b_gcs_windows"/"eicu"/"lab_gcs_windows.csv.gz"
    info = prior["databases"]["eicu"]
    if sha(previous) != info["input_windows_sha256"]:
        raise ValueError("Stage 04b input mismatch")
    path = stage/"eicu"/"lab_gcs_demo_windows.csv.gz"
    rows = pd.read_csv(path, dtype="string", keep_default_na=False)
    keys = ["stay_id", "patient_id", "landmark_hours"]
    old = pd.read_csv(previous, usecols=keys+["Platelets_min"], dtype="string", keep_default_na=False)
    if (len(rows) != info["windows"] or not rows[old.columns].equals(old)
            or rows.duplicated(["stay_id", "landmark_hours"]).any() or "SOFA" in rows):
        raise ValueError("04c keys, platelet values or row counts differ from 04b, or SOFA already exists")
    hour = pd.to_numeric(rows.landmark_hours, errors="raise")
    if not hour.isin(HOURS).all():
        raise ValueError("Unexpected landmark")
    day = rows.loc[hour.eq(24)].set_index("stay_id")
    if not rows.loc[hour.gt(24), "stay_id"].isin(day.index).all():
        raise ValueError("Missing 24-hour landmark in Stage 04c")
    audit = {}
    tables = [("apacheApsVar", APS), ("apachePredVar", PRED), ("respiratoryCare", RESP)]
    sources = [table(a.eicu_root, name, cols, day.index, audit) for name, cols in tables]
    platelets = pd.to_numeric(day.Platelets_min.replace("", pd.NA), errors="raise").astype(float)
    organ = components(*sources, platelets)
    n = organ.count(axis=1)
    total = organ.sum(axis=1, min_count=6)
    partial = organ.sum(axis=1, min_count=1).where(n.between(1, 5))
    details = organ.assign(components_n=n, SOFA=total, SOFA_partial=partial)
    rows["SOFA"] = rows.stay_id.map(total).where(hour.ge(24)).astype("Int64")
    available = rows.stay_id.map(n).where(hour.ge(24))
    coverage = pd.DataFrame({"eligible_stays": 1, "SOFA_n": rows.SOFA.notna(),
                             "partial_n": available.between(1, 5), "zero_components_n": available.eq(0),
                             "before_24h_n": hour.lt(24)}).groupby(hour).sum().reindex(HOURS, fill_value=0)
    coverage["SOFA_pct"] = coverage.SOFA_n.mul(100).div(coverage.eligible_stays.replace(0, np.nan))
    metadata = {"stage04c_manifest_sha256": sha(manifest), "stage04c_windows_sha256": sha(path),
                "script_sha256": sha(Path(__file__)), "windows": len(rows), "source_tables": audit,
                "definition": "P6 eICU day-one approximation; all six required; MAP-only cardiovascular; dialysis scores four",
                "assumed_available_at_hours": 24, "platelet_unit": "cells/uL"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage_out = Path(tmp)/"result"
        dest = stage_out/"eicu"
        dest.mkdir(parents=True)
        rows.to_csv(dest/"lab_gcs_demo_sofa_windows.csv.gz", index=False)
        details.to_csv(dest/"sofa_components_24h_local.csv.gz")
        coverage.to_csv(dest/"sofa_coverage.csv")
        (stage_out/"04d2_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
        stage_out.rename(output)
    print(coverage.to_string())
    print(output)


if __name__ == "__main__":
    main()
