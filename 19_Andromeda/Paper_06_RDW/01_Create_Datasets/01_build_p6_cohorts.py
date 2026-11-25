"""Build P6's mortality cohort from each patient's first recorded ICU stay."""
import argparse
import hashlib
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd


DATABASE_ROOT = Path("/home/ddimopoulos/Datasets/00_Datasets")


def load_codes(config, database):
    by_version = config[database]
    if set(by_version) != {"9", "10"}:
        raise ValueError(f"{database}: supply both ICD version lists, 9 and 10.")
    pairs = set()
    for version, codes in by_version.items():
        if not isinstance(codes, list):
            raise ValueError(f"{database}/{version}: expected a JSON list of strings")
        for code in codes:
            if not isinstance(code, str) or not re.fullmatch(
                r"[A-Za-z0-9]{2,7}(?:\.[A-Za-z0-9]{1,4})?", code.strip()
            ):
                raise ValueError(f"Invalid literal ICD code: {code!r}")
            normalized = code.strip().upper().replace(".", "")
            pair = (version, normalized)
            if pair in pairs:
                raise ValueError(f"Duplicate ICD code in {database}: {pair}")
            pairs.add(pair)
    if not pairs:
        raise ValueError(f"No ICD codes configured for {database}")
    return pairs


def table(root, name):
    for suffix in (".csv.gz", ".csv", ".parquet"):
        path = root / (name + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {name} (.csv.gz, .csv or .parquet) in {root}")


def frames(path, cols=None, chunksize=None):
    if path.suffix == ".parquet":
        if chunksize:
            from pyarrow.parquet import ParquetFile
            for batch in ParquetFile(path).iter_batches(columns=cols, batch_size=chunksize):
                yield batch.to_pandas().astype("string")
        else:
            yield pd.read_parquet(path, columns=cols).astype("string")
    else:
        options = dict(dtype="string", usecols=cols, keep_default_na=False, na_values=[""])
        if chunksize:
            yield from pd.read_csv(path, chunksize=chunksize, **options)
        else:
            yield pd.read_csv(path, **options)


def normalized(series):
    return series.str.strip().str.upper().str.replace(".", "", regex=False)


def mimic_hits(root, pairs, chunk_size):
    hits = defaultdict(set)
    path = table(root / "hosp", "diagnoses_icd")
    columns = ["subject_id", "hadm_id", "icd_code", "icd_version"]
    for part in frames(path, columns, chunk_size):
        codes = normalized(part["icd_code"])
        ver = part["icd_version"].str.strip()
        for version in ("9", "10"):
            allowed = {c for v, c in pairs if v == version}
            keep = ver.eq(version) & codes.isin(allowed)
            selected = part.loc[keep, ["subject_id", "hadm_id"]].assign(code=codes[keep])
            for pid, adm, code in selected.dropna().itertuples(index=False, name=None):
                hits[pid, adm].add(f"{version}:{code}")
    return hits


def eicu_hits(root, pairs, chunk_size):
    hits = defaultdict(set)
    # eICU has ICD-9 and ICD-10 together in one field, sometimes in the same row.
    allowed = {code for _, code in pairs}
    path = table(root, "diagnosis")
    for part in frames(path, ["patientunitstayid", "icd9code"], chunk_size):
        part = part.dropna().set_index("patientunitstayid")
        codes = normalized(part["icd9code"].str.split(",").explode())
        for stay, code in codes[codes.isin(allowed)].items():
            hits[stay].add(code)
    return hits


def mimic_index(stays):
    dates = stays["intime"]
    if dates.isna().any():
        return None, "unknown_icu_admission_time"
    first = stays.index[dates.eq(dates.min())]
    if len(first) != 1:
        return None, "tied_first_icu_time"
    return first[0], None


def eicu_index(stays):
    if stays["patienthealthsystemstayid"].nunique() > 1:
        years = stays["hospitaldischargeyear"]
        if years.isna().any() or stays.groupby("patienthealthsystemstayid")[years.name].nunique().gt(1).any():
            return None, "uncertain_hospital_year"
        earliest = stays.loc[years.eq(years.min())]
        if earliest["patienthealthsystemstayid"].nunique() != 1:
            return None, "multiple_hospitalizations_in_earliest_year"
        stays = earliest

    if len(stays) == 1:
        return stays.index[0], None

    # Both ranks apply only inside a single hospital encounter.
    visits = stays["unitvisitnumber"]
    offsets = stays["hospitaladmitoffset"]
    candidates = stays.index
    evidence = False
    if visits.notna().all() and visits.gt(0).all():
        candidates = candidates.intersection(stays.index[visits.eq(visits.min())])
        evidence = True
    if offsets.notna().all() and offsets.le(0).all():
        candidates = candidates.intersection(stays.index[offsets.eq(offsets.max())])
        evidence = True
    if evidence and len(candidates) == 1:
        return candidates[0], None
    return None, "uncertain_first_unit_stay"


def check_keys(frame, required, unique):
    if frame[required].isna().any().any() or frame.duplicated(unique).any():
        raise ValueError(f"Missing identifiers or non-unique key in input: {required}, {unique}")


def build(database, root, pairs, days, chunk_size, output):
    if database == "mimic":
        patient, stay = "subject_id", "stay_id"
        stays = next(frames(table(root / "icu", "icustays")))
        check_keys(stays, [patient, "hadm_id", stay], [stay])
        hits = mimic_hits(root, pairs, chunk_size)
        stays["matched_icd_codes"] = [
            "|".join(sorted(hits.get(key, ())))
            for key in zip(stays[patient], stays["hadm_id"])
        ]
        admission = next(frames(table(root / "hosp", "admissions"),
                                [patient, "hadm_id", "hospital_expire_flag"]))
        check_keys(admission, [patient, "hadm_id"], [patient, "hadm_id"])
        stays = stays.merge(admission, on=[patient, "hadm_id"], how="left", validate="many_to_one")
        for field in ("intime", "outtime"):
            stays[field] = pd.to_datetime(stays[field], errors="coerce")
        stays["icu_los_days"] = (stays["outtime"] - stays["intime"]).dt.total_seconds() / 86400
        # Use timestamp precision at the 240 h boundary; keep source LOS for interoperability.
        if "los" not in stays:
            stays["los"] = stays["icu_los_days"]
        stays["in_hospital_mortality"] = stays.pop("hospital_expire_flag").map({"0": 0, "1": 1}).astype("Int64")
        choose = mimic_index
    else:
        patient, stay = "uniquepid", "patientunitstayid"
        stays = next(frames(table(root, "patient")))
        check_keys(stays, [patient, "patienthealthsystemstayid", stay], [stay])
        hits = eicu_hits(root, pairs, chunk_size)
        stays["matched_icd_codes"] = stays[stay].map({k: "|".join(sorted(v)) for k, v in hits.items()}).fillna("")
        for field in ("unitvisitnumber", "hospitaladmitoffset", "hospitaldischargeyear", "unitdischargeoffset"):
            stays[field] = pd.to_numeric(stays[field], errors="coerce")
        stays["icu_los_days"] = stays["unitdischargeoffset"] / 1440
        stays["in_hospital_mortality"] = (
            stays["hospitaldischargestatus"].str.strip().str.lower().map({"alive": 0, "expired": 1}).astype("Int64")
        )
        choose = eicu_index

    # Restrict the search to people with a hit anywhere, but keep ALL their ICU rows for ranking.
    hit_patients = stays.loc[stays["matched_icd_codes"].ne(""), patient].unique()
    candidates = stays.loc[stays[patient].isin(hit_patients)]
    selected = []
    audit_rows = []
    for pid, group in candidates.groupby(patient, sort=False):
        idx, reason = choose(group)
        index_stay = None
        if idx is not None:
            row = stays.loc[idx]
            index_stay = row[stay]
            duration = row["icu_los_days"]
            if not row["matched_icd_codes"]:
                reason = "first_stay_without_configured_icd"
            elif pd.isna(duration) or not (0 < duration < float("inf")):
                reason = "invalid_index_duration"
            elif days is not None and duration > days:
                reason = "index_over_los_cap"
            elif pd.isna(row["in_hospital_mortality"]):
                reason = "unknown_index_mortality"
            else:
                selected.append(idx)
                reason = "included"
        audit_rows.append((pid, index_stay, reason))
    audit = pd.DataFrame(audit_rows, columns=[patient, "index_stay_id", "decision"])
    cohort = stays.loc[selected].sort_values(patient).copy()
    cohort["cohort_patient_id"] = cohort[patient]
    cohort["cohort_stay_id"] = cohort[stay]
    cohort["database"] = "MIMIC-IV" if database == "mimic" else "eICU"
    cohort.to_csv(output / f"{database}_stroke_first_icu_stay.csv.gz", index=False)
    audit.to_csv(output / f"{database}_index_audit.csv.gz", index=False)
    codes_seen = set().union(*hits.values()) if hits else set()
    configured = {f"{v}:{c}" if database == "mimic" else c for v, c in pairs}
    return {
        "input_icu_rows": len(stays), "input_patients": int(stays[patient].nunique()),
        "patients_with_any_icu_linked_match": len(hit_patients),
        "index_decisions": {k: int(v) for k, v in audit["decision"].value_counts().items()},
        "included_patients": len(cohort), "in_hospital_deaths": int(cohort["in_hospital_mortality"].sum()),
        "configured_codes_absent_from_diagnosis_table": sorted(configured - codes_seen),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icd", type=Path, default=Path(__file__).with_name("icd_codes.json"))
    parser.add_argument("--mimic-root", type=Path, default=DATABASE_ROOT / "mimic-iv-3_1")
    parser.add_argument("--eicu-root", type=Path, default=DATABASE_ROOT / "eicu-2_0")
    parser.add_argument("--database", choices=("all", "mimic", "eicu"), default="all")
    parser.add_argument("--output", type=Path, required=True, help="New cohort output directory")
    parser.add_argument("--max-icu-days", type=float, default=10, help="Inclusive cap, 0 disables it")
    parser.add_argument("--chunksize", type=int, default=250000)
    args = parser.parse_args()
    if not 0 <= args.max_icu_days < float("inf") or args.chunksize < 1:
        parser.error("Use a finite nonnegative LOS cap and a positive chunk size.")
    if args.output.exists():
        parser.error(f"Output already exists. Choose a new run directory: {args.output}")
    config_bytes = args.icd.read_bytes()
    config = json.loads(config_bytes.decode("utf-8-sig"))
    manifest = {"index_policy": "first_recorded_icu_before_icd_los_and_outcome",
                "max_icu_days": args.max_icu_days or None, "icd_sha256": hashlib.sha256(config_bytes).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "databases": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "cohorts"
        staged.mkdir()
        for db, root in (("mimic", args.mimic_root), ("eicu", args.eicu_root)):
            if args.database in ("all", db):
                result = build(db, root, load_codes(config, db), args.max_icu_days or None, args.chunksize, staged)
                manifest["databases"][db] = result
                print(f"{db}: {result['included_patients']} patients, {result['in_hospital_deaths']} hospital deaths")
        (staged / "icd_codes_used.json").write_bytes(config_bytes)
        (staged / "01_cohort_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staged.rename(args.output)


if __name__ == "__main__":
    main()
