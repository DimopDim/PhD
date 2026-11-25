"""P6 Stage 05: assemble labeled landmark rows and audit day-one eICU SOFA."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd


TARGET = "in_hospital_mortality"
ORGANS = ["resp", "cns", "liver", "renal", "cardio", "coag"]
HOURS = list(range(3, 49, 3))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path, **kwargs):
    return pd.read_csv(path, dtype="string", keep_default_na=False, **kwargs)


def eicu_components(folder, rows, dest):
    path = folder/"sofa_components_24h_local.csv.gz"
    details = read(path).set_index("stay_id", verify_integrity=True)
    day = rows.loc[rows.landmark_hours.eq(24)].set_index("stay_id")
    if set(details.index) != set(day.index):
        raise ValueError("eICU component stay IDs differ from the 24h landmark")
    details = details.reindex(day.index)
    parts = details[ORGANS].replace("", pd.NA).apply(pd.to_numeric, errors="raise")
    if not (parts.isna() | parts.isin(range(5))).all().all():
        raise ValueError("Invalid eICU component score")
    n = parts.count(axis=1)
    total = parts.sum(axis=1, min_count=6).astype("Int64")
    for actual, expected in [(details.components_n, n), (day.SOFA, total), (details.SOFA, total),
                             (details.SOFA_partial, parts.sum(axis=1, min_count=1).where(n.between(1,5)))]:
        actual_score = pd.to_numeric(actual.replace("", pd.NA), errors="raise").astype("Int64")
        if not actual_score.equals(expected.astype("Int64")):
            raise ValueError("eICU component counts or totals disagree with 04d2")
    summary = pd.DataFrame({"available_n": parts.count(), "missing_n": parts.isna().sum(),
                            "only_missing_component_n": parts.loc[n.eq(5)].isna().sum()})
    summary.index.name = "component"
    summary.to_csv(dest/"sofa_components_24h.csv")
    n.value_counts().reindex(range(7), fill_value=0).rename_axis("components_n").rename("stays").to_csv(
        dest/"sofa_completeness_24h.csv")
    print("eICU 24h components\n", summary.to_string())
    return sha(path)


def assemble(data, stage, db, folder, manifest_name, dest):
    dest.mkdir()
    path = folder/db/"lab_gcs_demo_sofa_windows.csv.gz"
    manifest_path = folder/manifest_name
    audit = json.loads(manifest_path.read_bytes())
    previous = stage/db/"lab_gcs_demo_windows.csv.gz"
    key = "input_windows_sha256" if db == "mimic" else "stage04c_windows_sha256"
    if audit[key] != sha(previous) or audit["stage04c_manifest_sha256"] != sha(stage/"04c_manifest.json"):
        raise ValueError(f"{db}: Stage 04c lineage mismatch")
    rows = read(path)
    old = read(previous)
    if (len(rows) != audit["windows"] or TARGET in rows or set(rows) != set(old) | {"SOFA"}
            or not rows[old.columns].equals(old)):
        raise ValueError(f"{db}: Stage 04d differs from its Stage 04c input")
    rows["landmark_hours"] = pd.to_numeric(rows.landmark_hours, errors="raise")
    if not rows.landmark_hours.isin(HOURS).all() or rows.duplicated(["stay_id","landmark_hours"]).any():
        raise ValueError(f"{db}: invalid landmark keys")
    path02 = data/"02_raw_events"/db/"cohort_summary.csv.gz"
    cohort = read(path02, usecols=["stay_id","patient_id",TARGET]).set_index("stay_id", verify_integrity=True)
    if not rows.stay_id.map(cohort.patient_id).eq(rows.patient_id).fillna(False).all():
        raise ValueError(f"{db}: patient/stay linkage mismatch")
    y = rows.stay_id.map(cohort[TARGET])
    if not y.isin(["0","1"]).all():
        raise ValueError(f"{db}: missing or invalid mortality label")
    rows[TARGET] = y.astype(int)
    sofa = pd.to_numeric(rows.SOFA.replace("", pd.NA), errors="raise").astype("Int64")
    if not sofa.dropna().between(0,24).all() or sofa[rows.landmark_hours.lt(24)].notna().any():
        raise ValueError(f"{db}: invalid SOFA value or early availability")
    day = rows.loc[rows.landmark_hours.eq(24), ["stay_id"]].assign(score=sofa).set_index("stay_id")
    late = rows.landmark_hours.ge(24)
    if not rows.loc[late,"stay_id"].isin(day.index).all() or not sofa[late].equals(
            rows.loc[late,"stay_id"].map(day.score).astype("Int64")):
        raise ValueError(f"{db}: day-one SOFA differs across landmarks")
    metadata = {"windows_sha256":sha(path), "cohort_summary_sha256":sha(path02),
                "stage04d_manifest_sha256":sha(manifest_path), "windows":len(rows),
                "patients":rows.patient_id.nunique(), "stays":rows.stay_id.nunique()}
    if db == "eicu":
        metadata["components_sha256"] = eicu_components(folder/db, rows, dest)
    report = rows.groupby("landmark_hours")[TARGET].agg(eligible_stays="size", deaths="sum").reindex(HOURS, fill_value=0)
    report["mortality_pct"] = report.deaths.div(report.eligible_stays.where(report.eligible_stays.gt(0))).mul(100)
    report["SOFA_n"] = sofa.groupby(rows.landmark_hours).count().reindex(HOURS, fill_value=0)
    report.to_csv(dest/"landmark_summary.csv")
    rows.to_csv(dest/"mortality_windows.csv.gz", index=False)
    print(db, report.loc[[3,24,48]].to_string(), sep="\n")
    return metadata, set(rows.columns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--stage04c-dir", type=Path)
    p.add_argument("--mimic-dir", type=Path)
    p.add_argument("--eicu-dir", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    data = a.run_dir/"data"
    stage = a.stage04c_dir or data/"04c_demographics_windows_v3_full_stay_height"
    out = a.output or data/"05_mortality_windows"
    if out.exists():
        p.error(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"script_sha256":sha(Path(__file__)), "stage04c_manifest_sha256":sha(stage/"04c_manifest.json"),
                "target":TARGET, "databases":{}}
    schemas = []
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)/"stage05"
        root.mkdir()
        for db, folder, name in [("mimic",a.mimic_dir or data/"04d1_mimic_sofa","04d1_manifest.json"),
                                 ("eicu",a.eicu_dir or data/"04d2_eicu_sofa","04d2_manifest.json")]:
            meta, schema = assemble(data, stage, db, folder, name, root/db)
            manifest["databases"][db] = meta
            schemas.append(schema)
        if schemas[0] != schemas[1]:
            raise ValueError(f"Database window schemas differ: {schemas[0] ^ schemas[1]}")
        (root/"05_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        root.rename(out)
    print(out)


if __name__ == "__main__":
    main()
