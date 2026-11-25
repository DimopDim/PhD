"""Harmonize the six fixed inputs to the P6 hematological biomarkers."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unicodedata

import numpy as np
import pandas as pd


SOURCES = {"mimic": ("MIMIC-IV", "labevents"), "eicu": ("eICU", "lab")}
INPUTS = ["database", "patient_id", "stay_id", "source_table", "source_itemid", "source_variable",
          "value", "unit", "unit_interface", "event_offset_minutes", "available_offset_minutes", "time_basis"]
OUTPUT = ["database", "patient_id", "stay_id", "concept", "value", "target_unit",
          "event_offset_minutes", "available_offset_minutes", "time_basis",
          "source_itemid", "source_variable", "unit", "unit_interface", "factor"]
CONCEPTS = {"RDW": "%", "Albumin": "g/dL", "WBC": "cells/uL", "Platelets": "cells/uL",
            "Lymphocytes_pct": "%", "Neutrophils_pct": "%"}
AUDIT = ["source_itemid", "source_variable", "concept", "unit", "unit_interface", "decision"]
CSV = dict(dtype="string", keep_default_na=False)


def unit_key(unit):
    return (unicodedata.normalize("NFKC", unit).casefold().replace("μ", "u")
            .replace("mcl", "ul").replace("mm^3", "mm3").replace(" ", "")
            .replace("×", "x"))


def conversion_rules():
    groups = {
        "%": {1: ["%", "percent", "pct", "percentage"]},
        "g/dL": {1: ["g/dL", "gm/dL", "g/100mL"], 0.1: ["g/L", "gm/L"],
                 0.001: ["mg/dL"]},
        "cells/uL": {
            1: ["cells/uL", "cells/mm3", "cells/cu mm", "/uL", "/mm3", "#/uL", "#/mm3"],
            1000: ["K/uL", "K/mm3", "K/cu mm", "K/cumm", "thou/uL", "thousand/uL",
                   "10^3/uL", "x10^3/uL", "10*3/uL", "10³/uL", "x10³/uL",
                   "10^3/mm3", "x10^3/mm3", "10^9/L", "x10^9/L", "10*9/L",
                   "10⁹/L", "x10⁹/L", "thousand/mm3", "/nL", "bil/L",
                   "K/cmm", "K/mm cu", "TH/cmm", "TH/cumm", "TH/mm3", "TH/uL",
                   "THS/uL", "THOU/cmm", "THOU/cumm", "1000/cmm", "*10^3/uL",
                   "10(3)/uL", "x10(3)/uL", "x(10)3/uL", "x10 3/uL"]}}
    return {(target, unit_key(alias)): factor for target, factors in groups.items()
            for factor, aliases in factors.items() for alias in aliases}


RULES = conversion_rules()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registry(path, db):
    names = ["source_table", "source_itemid", "source_variable", "concept", "target_unit"]
    frame = pd.read_csv(path, **CSV)
    frame = frame.loc[frame.database.eq(db), names].copy()
    if (len(frame) != len(CONCEPTS) or dict(zip(frame.concept, frame.target_unit)) != CONCEPTS
            or not frame.source_table.eq(SOURCES[db][1]).all()):
        raise ValueError(f"{db}: unexpected source mapping")
    frame["label_key"] = frame.source_variable.str.strip().str.casefold()
    frame["item_key"] = frame.source_itemid
    keys = ["item_key", "label_key"]
    if frame.duplicated(keys).any():
        raise ValueError(f"{db}: ambiguous mapping")
    return frame


def unit_decision(concept, target, primary, interface):
    main, other = unit_key(primary), unit_key(interface)
    if concept == "RDW":
        if "fl" in (main, other):
            return "rdw_volume_unit", None
        # Bare CV describes the RDW variant but does not establish its scale alone.
        if other == "%cv" or (other == "cv" and RULES.get(("%", main)) == 1):
            other = "%"
        if main == "%cv" or (main == "cv" and RULES.get(("%", other)) == 1):
            main = "%"
    if concept in ("Lymphocytes_pct", "Neutrophils_pct"):
        main = "%" if main == "%wbc" else main
        other = "%" if other == "%wbc" else other
    source = main or other
    if not source:
        return "missing_unit", None
    factor = RULES.get((target, source))
    if factor is None:
        return "unknown_unit", None
    alt = RULES.get((target, other))
    if other and alt is None:
        return "unverified_interface_unit", None
    if main and alt is not None and alt != factor:
        return "conflicting_units", None
    return "accepted", factor


def process(db, raw, output, info, mapping_path, size):
    db_label, table = SOURCES[db]
    rules = registry(mapping_path, db)
    source_dir, dest = raw / db, output / db
    dest.mkdir()
    cohort = pd.read_csv(source_dir / "cohort_summary.csv.gz", **CSV).set_index("stay_id")
    if not cohort.index.is_unique or cohort.index.isin([""]).any() or len(cohort) != info["included_patients"]:
        raise ValueError(f"{db}: cohort keys or patient count differ from Stage 02")
    end = pd.to_numeric(cohort.end_minutes, errors="coerce")
    valid = cohort.interval_status.eq("ok")
    if (valid.ne(end.notna()).any() or not end.loc[valid].between(0, 2880).all()
            or (~valid).sum() != info["stays_without_observation_interval"]):
        raise ValueError(f"{db}: inconsistent Stage 02 interval status")
    source = source_dir / (table + ".csv.gz")
    raw_count = accepted = matched = 0
    audits = Counter()
    available = {name: set() for name in CONCEPTS}
    measured = {name: set() for name in CONCEPTS}
    with gzip.open(dest / "labs.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=3) as handle:
        pd.DataFrame(columns=OUTPUT).to_csv(handle, index=False)
        for chunk in pd.read_csv(source, chunksize=size, usecols=INPUTS, **CSV):
            raw_count += len(chunk)
            if not (chunk.database.eq(db_label) & chunk.source_table.eq(table)).all():
                raise ValueError(f"{source}: incorrect source or database")
            chunk["label_key"] = chunk.source_variable.str.strip().str.casefold()
            chunk["item_key"] = chunk.source_itemid.str.strip().str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
            # eICU labtypeid is a class shared by many analytes; never use it alone.
            relevant = chunk.label_key.isin(rules.label_key)
            if db == "mimic":
                relevant |= chunk.item_key.isin(rules.item_key)
            rows = chunk.loc[relevant].merge(rules[["item_key", "label_key", "concept", "target_unit"]],
                                             on=["item_key", "label_key"], how="left", validate="many_to_one")
            if rows.empty:
                continue
            matched += int(rows.concept.notna().sum())
            rows["concept"] = rows.concept.fillna("")
            rows["target_unit"] = rows.target_unit.fillna("")
            keys = ["concept", "target_unit", "unit", "unit_interface"]
            combos = rows[keys].drop_duplicates().copy()
            decisions = [unit_decision(*k) for k in combos.itertuples(index=False, name=None)]
            combos["decision"], combos["factor"] = zip(*decisions)
            rows = rows.merge(combos, on=keys, validate="many_to_one")
            rows.loc[rows.concept.eq(""), "decision"] = "source_mismatch"
            val = pd.to_numeric(rows.value, errors="coerce").astype(float)
            rows["value"] = val * pd.to_numeric(rows.factor, errors="coerce").astype(float)
            bad = ~np.isfinite(rows.value) | val.eq(999999)
            rows.loc[rows.decision.eq("accepted") & bad, "decision"] = "invalid_value"
            audits.update(rows.groupby(AUDIT, sort=False).size().to_dict())
            use = rows.loc[rows.decision.eq("accepted")].copy()
            if use.empty:
                continue
            limit = use.stay_id.map(end)
            when = pd.to_numeric(use.event_offset_minutes, errors="coerce")
            known = use.available_offset_minutes.ne("")
            ready = pd.to_numeric(use.available_offset_minutes, errors="coerce")
            if (not use.stay_id.map(cohort.patient_id).eq(use.patient_id).fillna(False).all()
                    or not when.between(0, limit).fillna(False).all()
                    or not ready[known].between(when[known], limit[known]).fillna(False).all()
                    or not known.eq(use.time_basis.ne("unknown")).all()):
                raise ValueError(f"{db}: unexpected patient association or timing in Stage 02 observations")
            for name, group in use.groupby("concept"):
                measured[name].update(group.stay_id)
                available[name].update(group.loc[known.loc[group.index], "stay_id"])
            use[OUTPUT].to_csv(handle, index=False, header=False)
            accepted += len(use)
    if raw_count != info["tables"][table]["events"]:
        raise ValueError(f"{source}: read {raw_count} rows, expected {info['tables'][table]['events']}")
    audit = pd.DataFrame([(*k, v) for k, v in sorted(audits.items())], columns=AUDIT + ["events"])
    audit.to_csv(dest / "unit_audit.csv", index=False)
    rows = []
    for name in [*CONCEPTS, "RDW_and_Albumin"]:
        if name == "RDW_and_Albumin":
            seen = measured["RDW"] & measured["Albumin"]
            timed = available["RDW"] & available["Albumin"]
        else:
            seen, timed = measured[name], available[name]
        rows.append([name, len(cohort), int(valid.sum()), len(seen), len(timed)])
    coverage = pd.DataFrame(rows, columns=["input", "cohort_stays", "valid_intervals", "stays_measured",
                                          "stays_with_known_availability"])
    coverage.to_csv(dest / "coverage.csv", index=False)
    counts = audit.groupby("decision").events.sum().to_dict() if not audit.empty else {}
    print(f"{db}: read {raw_count}, matched {matched}, accepted {accepted}; "
          f"RDW and albumin with known timing: {rows[-1][-1]}/{int(valid.sum())} stays", flush=True)
    return {"raw_lab_rows": raw_count, "exact_source_matches": matched, "harmonized_rows": accepted,
            "decisions": {k: int(v) for k, v in counts.items()}, "included_patients": len(cohort)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--database", choices=["all", *SOURCES], default="all")
    parser.add_argument("--chunksize", type=int, default=100000)
    args = parser.parse_args()
    if args.output.exists() or args.chunksize < 1:
        parser.error("Choose a new output directory and a positive chunk size.")
    prior = args.raw_dir / "02_raw_event_manifest.json"
    info = json.loads(prior.read_bytes())
    if info["horizon_hours"] != 48:
        raise ValueError("Expected P6 Stage 02 with a 48-hour observation horizon")
    mapping = Path(__file__).with_name("lab_mapping.csv")
    result = {"stage02_manifest_sha256": digest(prior), "icd_sha256": info["icd_sha256"],
              "max_icu_days": info["max_icu_days"], "horizon_hours": 48, "mapping_sha256": digest(mapping),
              "script_sha256": digest(Path(__file__)), "databases": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "data"
        staged.mkdir()
        for db in SOURCES if args.database == "all" else [args.database]:
            result["databases"][db] = process(db, args.raw_dir, staged, info["databases"][db], mapping, args.chunksize)
        (staged / "03a_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        staged.rename(args.output)


if __name__ == "__main__":
    main()
