"""Build P6 cumulative hematology windows and coverage by ICU landmark."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


HOURS = range(3, 49, 3)
STATS = ["min", "median", "mean", "max"]
UNITS = {"WBC": "cells/uL", "Platelets": "cells/uL", "RDW": "%", "Albumin": "g/dL",
         "Lymphocytes_pct": "%", "Neutrophils_pct": "%"}
MEASURED = ["WBC", "Platelets", "RDW", "Albumin"]
DERIVED = ["ANC", "NLR", "PLR", "RAR"]
CSV = dict(dtype="string", keep_default_na=False)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def times(series):
    return pd.to_datetime(series.replace("", pd.NA), format="mixed", errors="raise")


def admissions(root):
    cols = ["subject_id", "hadm_id", "dischtime", "deathtime"]
    for suffix in (".csv.gz", ".csv", ".parquet"):
        path = root / "hosp" / ("admissions" + suffix)
        if path.is_file():
            if suffix == ".parquet":
                return pd.read_parquet(path, columns=cols).astype("string")
            return pd.read_csv(path, usecols=cols, **CSV)
    raise FileNotFoundError(f"Missing MIMIC admissions table in {root / 'hosp'}")


def eligibility(db, source, raw, mimic_root, counts):
    path = source / f"{db}_stroke_first_icu_stay.csv.gz"
    if digest(path) != counts["cohort_sha256"]:
        raise ValueError(f"{db}: Stage 01 cohort differs from the Stage 02 input")
    native = pd.read_csv(path, **CSV).set_index("cohort_stay_id", verify_integrity=True)
    cohort = pd.read_csv(raw / db / "cohort_summary.csv.gz", **CSV).set_index("stay_id", verify_integrity=True)
    if (len(cohort) != counts["included_patients"] or set(cohort.index) != set(native.index)
            or not cohort.patient_id.eq(native.cohort_patient_id.reindex(cohort.index)).all()):
        raise ValueError(f"{db}: inconsistent Stage 01/02 cohort")
    valid = cohort.loc[cohort.interval_status.eq("ok")].copy()
    stays = native.loc[valid.index].copy()
    if db == "mimic":
        extra = admissions(mimic_root).set_index(["subject_id", "hadm_id"], verify_integrity=True)
        keys = pd.MultiIndex.from_frame(stays[["subject_id", "hadm_id"]])
        if not keys.isin(extra.index).all():
            raise ValueError("Missing MIMIC hospital encounter for an eligible stay")
        joined = extra.reindex(keys).set_axis(stays.index)
        ends = pd.concat([times(stays.outtime), times(joined.dischtime), times(joined.deathtime)], axis=1)
        actual = (ends.min(axis=1) - times(stays.intime)).dt.total_seconds() / 60
    else:
        ends = [pd.to_numeric(stays.unitdischargeoffset, errors="raise")]
        if "hospitaldischargeoffset" in stays:
            ends.append(pd.to_numeric(stays.hospitaldischargeoffset.replace("", pd.NA), errors="raise"))
        actual = pd.concat(ends, axis=1).min(axis=1)
    clipped = pd.to_numeric(valid.end_minutes, errors="raise")
    if not np.allclose(actual.clip(upper=2880).astype(float), clipped.astype(float), rtol=0, atol=1e-7):
        raise ValueError(f"{db}: recovered end times disagree with Stage 02")
    valid["actual_end"] = actual
    return valid


def lab_events(path, cohort, expected, db):
    cols = ["database", "stay_id", "patient_id", "concept", "target_unit", "value",
            "event_offset_minutes", "available_offset_minutes"]
    labs = pd.read_csv(path, usecols=cols, **CSV)
    if len(labs) != expected or not labs.database.eq({"mimic":"MIMIC-IV","eicu":"eICU"}[db]).all():
        raise ValueError(f"Unexpected lab file {path}")
    if (not labs.concept.isin(UNITS).all() or not labs.concept.map(UNITS).eq(labs.target_unit).all()
            or not labs.stay_id.isin(cohort.index).all()
            or not labs.stay_id.map(cohort.patient_id).eq(labs.patient_id).all()):
        raise ValueError(f"Invalid lab identifiers or units in {path}")
    usable = labs.loc[labs.available_offset_minutes.ne("")].copy()
    for col in ("value", "event_offset_minutes", "available_offset_minutes"):
        usable[col] = pd.to_numeric(usable[col], errors="raise").astype(float)
    limit = usable.stay_id.map(cohort.actual_end).clip(upper=2880)
    if (not np.isfinite(usable.value).all() or not usable.event_offset_minutes.between(0, limit).all()
            or not usable.available_offset_minutes.between(usable.event_offset_minutes, limit).all()):
        raise ValueError(f"Invalid lab timing or values in {path}")
    return usable


def ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.ne(0))).replace([np.inf, -np.inf], np.nan)


def summarize(cohort, labs, hour):
    cutoff = hour * 60
    live = cohort.loc[cohort.actual_end.gt(cutoff), ["patient_id"]].copy()
    rows = labs.loc[labs.available_offset_minutes.le(cutoff) & labs.stay_id.isin(live.index)]
    sums = rows.groupby(["stay_id", "concept"]).value.agg(STATS).unstack("concept").reindex(index=live.index)
    live["landmark_hours"] = hour
    coverage = []
    for stat in STATS:
        s = sums.reindex(columns=pd.MultiIndex.from_product([[stat], list(UNITS)]))
        s.columns = list(UNITS)
        alc = s.WBC * (s.Lymphocytes_pct / 100)
        s["ANC"] = s.WBC * (s.Neutrophils_pct / 100)
        s["NLR"] = ratio(s.ANC, alc)
        s["PLR"] = ratio(s.Platelets, alc)
        s["RAR"] = ratio(s.RDW, s.Albumin)
        both = int((s.RDW.notna() & s.Albumin.notna()).sum())
        for feature in MEASURED + DERIVED:
            live[f"{feature}_{stat}"] = s[feature]
        record = {"landmark_hours": hour, "statistic": stat, "eligible_stays": len(live),
                  "RDW_and_Albumin_n": both}
        record.update({f"{name}_n": int(s[name].notna().sum()) for name in [*UNITS, *DERIVED]})
        record["RAR_pct"] = 100 * record["RAR_n"] / len(live) if len(live) else np.nan
        coverage.append(record)
    return live.reset_index(), coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mimic-root", type=Path,
                        default=Path("/home/ddimopoulos/Datasets/00_Datasets/mimic-iv-3_1"))
    parser.add_argument("--database", choices=["all", "mimic", "eicu"], default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = args.run_dir / "data"
    stage1, stage2, stage3 = [data / n for n in ["01_cohorts", "02_raw_events", "03a_harmonized_labs_v2"]]
    out = args.output or data / "04a_lab_windows"
    if out.exists():
        parser.error(f"Output already exists: {out}")
    p1, p2, p3 = stage1/"01_cohort_manifest.json", stage2/"02_raw_event_manifest.json", stage3/"03a_manifest.json"
    raw, harmonized = [json.loads(p.read_bytes()) for p in (p2, p3)]
    if (digest(p1) != raw["stage01_manifest_sha256"] or digest(p2) != harmonized["stage02_manifest_sha256"]
            or harmonized["horizon_hours"] != 48 or harmonized["icd_sha256"] != raw["icd_sha256"]):
        raise ValueError("The Stage 01, 02 and 03a results do not belong to the same run")
    manifest = {"stage03a_manifest_sha256": digest(p3), "script_sha256": digest(Path(__file__)),
                "icd_sha256": raw["icd_sha256"], "max_icu_days": raw["max_icu_days"],
                "landmarks_hours": list(HOURS), "eligible_when": "actual_end_minutes > landmark_minutes",
                "databases": {}}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "windows"
        for db in (["mimic", "eicu"] if args.database == "all" else [args.database]):
            dest = staged / db
            dest.mkdir(parents=True)
            cohort = eligibility(db, stage1, stage2, args.mimic_root, raw["databases"][db])
            path = stage3 / db / "labs.csv.gz"
            expected = harmonized["databases"][db]["harmonized_rows"]
            labs = lab_events(path, cohort, expected, db)
            coverage = []
            total = 0
            with gzip.open(dest/"lab_windows.csv.gz", "wt", encoding="utf-8", newline="") as handle:
                for h in HOURS:
                    frame, counts = summarize(cohort, labs, h)
                    frame.to_csv(handle, index=False, header=h == 3)
                    coverage.extend(counts)
                    total += len(frame)
            report = pd.DataFrame(coverage)
            report.to_csv(dest/"coverage_by_landmark.csv", index=False)
            median = report.loc[report.statistic.eq("median"), ["landmark_hours","eligible_stays","RAR_n","RAR_pct"]]
            print(db, median.to_string(index=False), sep="\n", flush=True)
            manifest["databases"][db] = {"valid_intervals": len(cohort), "windows": total,
                                         "lab_rows_with_known_time": len(labs), "lab_sha256": digest(path)}
        (staged/"04a_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staged.rename(out)


if __name__ == "__main__":
    main()
