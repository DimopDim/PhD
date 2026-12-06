#!/usr/bin/env python3
"""P6 Stage 01 — build and audit stroke cohorts.

Default: construct both ICD phenotypes, publish the selected cohort and run
the ICD consistency/count audit, including patient-level stroke type. Optional: APACHE admissiondx scan and raw
feature inventory. No predictor, BMI, score or landmark row is constructed.
Serial or MPI execution; each database/source is assigned to one rank.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# Cohort construction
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


def mimic_hits(root, pairs, chunk_size, evidence_path):
    """Retain ICD version, billing priority and matching diagnosis evidence."""
    hits, primary = defaultdict(set), defaultdict(set)
    path = table(root / "hosp", "diagnoses_icd")
    columns = ["subject_id", "hadm_id", "icd_code", "icd_version", "seq_num"]
    with evidence_path.open("w", encoding="utf-8", newline="") as out:
        pd.DataFrame(columns=columns + ["matched_code", "is_primary"]).to_csv(out, index=False)
        for part in frames(path, columns, chunk_size):
            codes = normalized(part["icd_code"])
            ver = part["icd_version"].str.strip()
            for version in ("9", "10"):
                allowed = {c for v, c in pairs if v == version}
                keep = ver.eq(version) & codes.isin(allowed)
                selected = part.loc[keep.fillna(False)].dropna(subset=["subject_id", "hadm_id"]).copy()
                selected["matched_code"] = version + ":" + codes.loc[selected.index]
                selected["is_primary"] = pd.to_numeric(selected["seq_num"], errors="coerce").eq(1).fillna(False)
                selected.to_csv(
                    out,
                    columns=columns + ["matched_code", "is_primary"],
                    index=False,
                    header=False,
                )
                for pid, adm, code, is_primary in selected[["subject_id", "hadm_id", "matched_code", "is_primary"]].itertuples(index=False, name=None):
                    hits[pid, adm].add(code)
                    if is_primary:
                        primary[pid, adm].add(code)
    return hits, primary


def eicu_hits(root, pairs, chunk_size, evidence_path):
    """Match literal ICD tokens; priority and time belong to the same diagnosis row."""
    hits, primary = defaultdict(set), defaultdict(set)
    # The source has no separate version field. Reject an ambiguous configured token.
    versions = {}
    for version, code in pairs:
        if code in versions and versions[code] != version:
            raise ValueError(f"Ambiguous eICU code across ICD versions: {code}")
        versions[code] = version
    path = table(root, "diagnosis")
    cols = ["patientunitstayid", "icd9code", "diagnosispriority", "diagnosisoffset", "diagnosisstring"]
    with evidence_path.open("w", encoding="utf-8", newline="") as out:
        pd.DataFrame(columns=cols + ["matched_code", "is_primary"]).to_csv(out, index=False)
        for part in frames(path, cols, chunk_size):
            part = part.dropna(subset=["patientunitstayid", "icd9code"]).copy()
            part["matched_code"] = part["icd9code"].str.split(",")
            part = part.explode("matched_code", ignore_index=True)
            part["matched_code"] = normalized(part["matched_code"])
            selected = part.loc[part["matched_code"].isin(versions)].copy()
            selected["is_primary"] = selected["diagnosispriority"].str.strip().str.casefold().eq("primary").fillna(False)
            selected.to_csv(
                out,
                columns=cols + ["matched_code", "is_primary"],
                index=False,
                header=False,
            )
            for stay, code, is_primary in selected[["patientunitstayid", "matched_code", "is_primary"]].itertuples(index=False, name=None):
                hits[stay].add(code)
                if is_primary:
                    primary[stay].add(code)
    return hits, primary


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


def build(database, root, pairs, days, chunk_size, output, diagnosis_mode):
    """Rank all recorded stays before applying diagnosis or outcome criteria."""
    evidence = output / f"{database}_diagnosis_evidence.csv"
    if database == "mimic":
        patient, stay = "subject_id", "stay_id"
        stays = next(frames(table(root / "icu", "icustays")))
        check_keys(stays, [patient, "hadm_id", stay], [stay])
        hits, primary = mimic_hits(root, pairs, chunk_size, evidence)
        stays["matched_icd_codes"] = [
            "|".join(sorted(hits.get(key, ())))
            for key in zip(stays[patient], stays["hadm_id"])
        ]
        stays["primary_matched_icd_codes"] = [
            "|".join(sorted(primary.get(key, ())))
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
        hits, primary = eicu_hits(root, pairs, chunk_size, evidence)
        stays["matched_icd_codes"] = stays[stay].map({k: "|".join(sorted(v)) for k, v in hits.items()}).fillna("")
        stays["primary_matched_icd_codes"] = stays[stay].map({k: "|".join(sorted(v)) for k, v in primary.items()}).fillna("")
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
        matched_codes = primary_codes = ""
        if idx is not None:
            row = stays.loc[idx]
            index_stay = row[stay]
            matched_codes = row["matched_icd_codes"]
            primary_codes = row["primary_matched_icd_codes"]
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
        audit_rows.append((pid, index_stay, matched_codes, primary_codes, reason))
    audit = pd.DataFrame(audit_rows, columns=[patient, "index_stay_id", "matched_icd_codes", "primary_matched_icd_codes", "decision_any"])
    audit["decision_primary"] = audit["decision_any"]
    audit.loc[audit["decision_any"].eq("included") & audit["primary_matched_icd_codes"].eq(""), "decision_primary"] = "no_primary_icd_on_index_stay"
    audit["decision"] = audit[f"decision_{diagnosis_mode}"]
    cohort = stays.loc[selected].sort_values(patient).copy()
    cohort["cohort_patient_id"] = cohort[patient]
    cohort["cohort_stay_id"] = cohort[stay]
    cohort["database"] = "MIMIC-IV" if database == "mimic" else "eICU"
    # Classify using exactly the diagnosis scope defining each phenotype.
    # A mixed code pattern is retained for review, never assigned arbitrarily.
    strict = cohort.loc[cohort["primary_matched_icd_codes"].ne("")].copy()
    type_lookup = stroke_type_lookup(database, pairs)
    cohort["stroke_type"] = cohort["matched_icd_codes"].map(
        lambda value: classify_stroke_type(value, type_lookup))
    strict["stroke_type"] = strict["primary_matched_icd_codes"].map(
        lambda value: classify_stroke_type(value, type_lookup))
    audit["stroke_type_any"] = audit["matched_icd_codes"].map(
        lambda value: classify_stroke_type(value, type_lookup))
    audit["stroke_type_primary"] = audit["primary_matched_icd_codes"].map(
        lambda value: classify_stroke_type(value, type_lookup))
    audit["stroke_type"] = audit[f"stroke_type_{diagnosis_mode}"]
    for frame in (cohort, strict):
        require(frame.stroke_type.isin(STROKE_TYPES).all(),
                f"{database}: included patient without a valid stroke type")
    broad_types = stroke_type_summary(cohort)
    primary_types = stroke_type_summary(strict)
    cohort.to_csv(output / f"{database}_stroke_first_icu_stay_any.csv.gz", index=False)
    strict.to_csv(output / f"{database}_stroke_first_icu_stay_primary.csv.gz", index=False)
    broad_count = len(cohort)
    broad_deaths = int(cohort["in_hospital_mortality"].sum())
    cohort = strict if diagnosis_mode == "primary" else cohort
    cohort.to_csv(output / f"{database}_stroke_first_icu_stay.csv.gz", index=False)
    audit.to_csv(output / f"{database}_index_audit.csv.gz", index=False)
    codes_seen = set().union(*hits.values()) if hits else set()
    configured = {f"{v}:{c}" if database == "mimic" else c for v, c in pairs}
    return {
        "input_icu_rows": len(stays), "input_patients": int(stays[patient].nunique()),
        "patients_with_any_icu_linked_match": len(hit_patients),
        "any_icd_patients": broad_count, "any_icd_deaths": broad_deaths,
        "primary_icd_patients": len(strict), "primary_icd_deaths": int(strict["in_hospital_mortality"].sum()),
        "index_decisions_any": {k: int(v) for k, v in audit["decision_any"].value_counts().items()},
        "index_decisions_primary": {k: int(v) for k, v in audit["decision_primary"].value_counts().items()},
        "index_decisions": {k: int(v) for k, v in audit["decision"].value_counts().items()},
        "included_patients": len(cohort), "in_hospital_deaths": int(cohort["in_hospital_mortality"].sum()),
        "stroke_type_counts_any": broad_types,
        "stroke_type_counts_primary": primary_types,
        "stroke_type_counts": stroke_type_summary(cohort),
        "configured_codes_absent_from_diagnosis_table": sorted(configured - codes_seen),
    }

# ICD audit
CATEGORIES = ('ischemic_stroke', 'subarachnoid_hemorrhage', 'intracerebral_hemorrhage')
STROKE_TYPES = ('ischemic', 'hemorrhagic', 'mixed')
DEFAULT_EICU = Path('/home/ddimopoulos/Datasets/00_Datasets/eicu-2_0')


def read_csv(path):
    """Preserve identifiers and ICD strings, including leading zeroes."""
    return pd.read_csv(path, dtype='string', keep_default_na=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def category(version, code):
    """Map only codes explicitly present in the Stage 01 configuration."""
    if (version == '9' and code.startswith(('433', '434')) and code.endswith('1')) or (version == '10' and code.startswith('I63')):
        return CATEGORIES[0]
    if (version == '9' and code == '430') or (version == '10' and code.startswith('I60')):
        return CATEGORIES[1]
    if (version == '9' and code == '431') or (version == '10' and code.startswith('I61')):
        return CATEGORIES[2]
    return 'unmapped'


def stroke_type_lookup(db, pairs):
    """Collapse the configured ICD categories into two clinical types."""
    lookup = {}
    for version, code in pairs:
        token = f"{version}:{code}" if db == "mimic" else code
        cat = category(version, code)
        require(cat in CATEGORIES, f"{db}: unmapped configured ICD {version}:{code}")
        require(token not in lookup, f"{db}: ambiguous configured ICD token {token}")
        lookup[token] = "ischemic" if cat == CATEGORIES[0] else "hemorrhagic"
    return lookup


def classify_stroke_type(value, lookup):
    matched = tokens(value)
    require(matched.issubset(lookup), f"Unknown ICD tokens: {matched - set(lookup)}")
    types = {lookup[code] for code in matched}
    if not types:
        return "no_match"
    if len(types) == 2:
        return "mixed"
    return next(iter(types))


def stroke_type_summary(frame):
    """Disjoint patient counts and outcomes; mixed is a coding flag."""
    require(frame.stroke_type.isin(STROKE_TYPES).all(), "Invalid cohort stroke_type")
    require(not frame.cohort_patient_id.duplicated().any(), "Duplicate cohort patient")
    result = {}
    for kind in STROKE_TYPES:
        sub = frame.loc[frame.stroke_type.eq(kind)]
        n = len(sub)
        deaths = int(pd.to_numeric(sub.in_hospital_mortality).sum())
        result[kind] = dict(patients=n, deaths=deaths, survivors=n-deaths,
                            mortality_pct=100*deaths/n if n else None)
    require(sum(v["patients"] for v in result.values()) == len(frame),
            "Stroke type counts do not sum to cohort size")
    return result


def code_mapping(config, db):
    rows = []
    for version, codes in config[db].items():
        for original in codes:
            code = original.strip().upper().replace('.', '')
            token = f'{version}:{code}' if db == 'mimic' else code
            rows.append((token, version, original, category(version, code)))
    mapping = pd.DataFrame(rows, columns=['matched_code', 'icd_version', 'configured_code', 'stroke_category'])
    require(not mapping.matched_code.duplicated().any(), f'{db}: ambiguous configured codes')
    return mapping


def tokens(value):
    return set(filter(None, value.split('|')))


def summarize(frame, keys, denominator):
    """Frame must contain one row per patient per grouping combination."""
    distinct = frame.drop_duplicates(keys + ['cohort_patient_id'])
    result = distinct.groupby(keys, dropna=False).mortality.agg(patients='size', deaths='sum').reset_index()
    result['survivors'] = result.patients - result.deaths
    result['mortality_pct'] = 100 * result.deaths / result.patients
    result['cohort_pct'] = 100 * result.patients / denominator if denominator else float('nan')
    return result


def load_cohort(path):
    cohort = read_csv(path)
    require(cohort.cohort_patient_id.ne('').all() and cohort.cohort_stay_id.ne('').all(), f'{path}: missing identifiers')
    require(not cohort.cohort_patient_id.duplicated().any() and not cohort.cohort_stay_id.duplicated().any(), f'{path}: duplicate patient/stay')
    require(cohort.in_hospital_mortality.isin(['0', '1']).all(), f'{path}: invalid outcome')
    cohort['mortality'] = cohort.in_hospital_mortality.astype(int)
    return cohort


def offset_summary(patient_times, denominator):
    """Earliest recorded diagnosis per patient; missing times stay missing."""
    t = patient_times.dropna()
    result = {'patients': denominator, 'known_offset': len(t), 'unknown_offset': denominator - len(t)}
    for label, limit in [('at_or_before_admission', 0), ('within_3h_including_preicu', 180), ('within_6h_including_preicu', 360), ('within_24h_including_preicu', 1440), ('within_48h_including_preicu', 2880)]:
        result[label] = int(t.le(limit).sum())
    result['median_offset_minutes'] = float(t.median()) if len(t) else None
    result['q1_offset_minutes'] = float(t.quantile(.25)) if len(t) else None
    result['q3_offset_minutes'] = float(t.quantile(.75)) if len(t) else None
    return result


def audit_database(db, src, dst, config, manifest):
    """Validate the existing exports, then describe both nested phenotypes."""
    mapping = code_mapping(config, db)
    mapping.to_csv(dst / f'{db}_code_mapping.csv', index=False)
    broad = load_cohort(src / f'{db}_stroke_first_icu_stay_any.csv.gz')
    strict = load_cohort(src / f'{db}_stroke_first_icu_stay_primary.csv.gz')
    lookup = stroke_type_lookup(db, load_codes(config, db))
    expected_strict = broad.loc[broad.primary_matched_icd_codes.ne('')].copy()
    expected_strict['stroke_type'] = expected_strict.primary_matched_icd_codes.map(
        lambda value: classify_stroke_type(value, lookup)).astype('string')
    check_cols = ['cohort_patient_id', 'cohort_stay_id', 'mortality', 'matched_icd_codes', 'primary_matched_icd_codes', 'stroke_type']
    def comparable(df):
        return df[check_cols].sort_values('cohort_patient_id').reset_index(drop=True)
    require(comparable(strict).equals(comparable(expected_strict)), f'{db}: primary cohort not the expected subset of any cohort')
    canonical = load_cohort(src / f'{db}_stroke_first_icu_stay.csv.gz')
    expected_canonical = strict if manifest['diagnosis_mode'] == 'primary' else broad
    require(comparable(canonical).equals(comparable(expected_canonical)), f'{db}: canonical cohort mismatch')
    for name, cohort in [('any', broad), ('primary', strict)]:
        code_col = 'matched_icd_codes' if name == 'any' else 'primary_matched_icd_codes'
        expected = cohort[code_col].map(lambda value: classify_stroke_type(value, lookup))
        require(cohort.stroke_type.eq(expected).all(), f'{db}: inconsistent {name} stroke_type')
        require(stroke_type_summary(cohort) == manifest['databases'][db][f'stroke_type_counts_{name}'],
                f'{db}: {name} stroke type counts differ from manifest')
        require(len(cohort) == manifest['databases'][db][f'{name}_icd_patients'], f'{db}: {name} patient count differs from manifest')
        require(int(cohort.mortality.sum()) == manifest['databases'][db][f'{name}_icd_deaths'], f'{db}: {name} death count differs from manifest')

    require(stroke_type_summary(canonical) == manifest['databases'][db]['stroke_type_counts'],
            f'{db}: canonical stroke type counts differ from manifest')
    type_rows = []
    for name, frame in [('any', broad), ('primary', strict), ('selected', canonical)]:
        for kind, values in stroke_type_summary(frame).items():
            type_rows.append(dict(database=db, cohort=name, stroke_type=kind, **values,
                                  cohort_pct=100*values['patients']/len(frame) if len(frame) else None))
    pd.DataFrame(type_rows).to_csv(dst / f'{db}_stroke_type_counts.csv', index=False)
    evidence = read_csv(src / f'{db}_diagnosis_evidence.csv')
    # MIMIC billing diagnoses belong to hospital encounters, not ICU stay IDs.
    join_keys = ['subject_id', 'hadm_id'] if db == 'mimic' else ['patientunitstayid']
    evidence = evidence.merge(broad[join_keys + ['cohort_patient_id', 'cohort_stay_id', 'mortality']], on=join_keys, how='inner', validate='many_to_one')
    require(evidence.is_primary.str.lower().isin(['true', 'false']).all(), f'{db}: invalid is_primary value')
    evidence['is_primary'] = evidence.is_primary.str.lower().eq('true')
    evidence = evidence.merge(mapping, on='matched_code', how='left', validate='many_to_one')
    require(evidence.stroke_category.notna().all(), f'{db}: evidence code not in configuration')
    # Compare diagnosis evidence with the exact code lists written by Stage 01.
    for scope, rows, col in [('any', evidence, 'matched_icd_codes'), ('primary', evidence[evidence.is_primary], 'primary_matched_icd_codes')]:
        actual = rows.groupby('cohort_patient_id').matched_code.agg(set).to_dict()
        for pid, value in broad[['cohort_patient_id', col]].itertuples(index=False, name=None):
            require(tokens(value) == actual.get(pid, set()), f'{db}: inconsistent {scope} evidence for patient {pid}')
    evidence.to_csv(dst / f'{db}_index_diagnosis_evidence.csv.gz', index=False)

    code_tables, cat_tables, multiple_tables, pattern_tables, offset_tables, apache_tables = [], [], [], [], [], []
    apache_cross_tables = []
    groups = {'any': broad, 'primary': strict, 'excluded_nonprimary': broad[broad.primary_matched_icd_codes.eq('')]}
    for name, cohort in groups.items():
        ev = evidence[evidence.cohort_patient_id.isin(cohort.cohort_patient_id)].copy()
        for scope, rows in [('any_match', ev), ('primary_match', ev[ev.is_primary])]:
            # Include zero-count configured codes and categories, not just observed ones.
            codes = summarize(rows, ['matched_code'], len(cohort))
            codes = mapping.merge(codes, on='matched_code', how='left')
            cats = summarize(rows, ['stroke_category'], len(cohort))
            cats = pd.DataFrame({'stroke_category': sorted(set(CATEGORIES) | set(mapping.stroke_category))}).merge(cats, how='left', on='stroke_category')
            for table, collection in [(codes, code_tables), (cats, cat_tables)]:
                for col in ['patients', 'deaths', 'survivors']:
                    table[col] = table[col].fillna(0).astype(int)
                if len(cohort):
                    table['cohort_pct'] = table.cohort_pct.fillna(0)
                table.insert(0, 'match_scope', scope)
                table.insert(0, 'cohort', name)
                collection.append(table)
            # Multiple ICD codes and multiple categories are distinct quantities.
            per_patient = cohort[['cohort_patient_id', 'mortality']].copy()
            by_patient = rows.groupby('cohort_patient_id')
            per_patient['distinct_codes'] = per_patient.cohort_patient_id.map(by_patient.matched_code.nunique()).fillna(0).astype(int)
            per_patient['distinct_categories'] = per_patient.cohort_patient_id.map(by_patient.stroke_category.nunique()).fillna(0).astype(int)
            per_patient['category_pattern'] = per_patient.cohort_patient_id.map(by_patient.stroke_category.agg(lambda x: '|'.join(sorted(set(x))))).fillna('no_match')
            for key in ['distinct_codes', 'distinct_categories']:
                tab = summarize(per_patient, [key], len(cohort)).rename(columns={key: 'number'})
                tab.insert(0, 'metric', key)
                tab.insert(0, 'match_scope', scope)
                tab.insert(0, 'cohort', name)
                multiple_tables.append(tab)
            patterns = summarize(per_patient, ['category_pattern'], len(cohort))
            patterns.insert(0, 'match_scope', scope)
            patterns.insert(0, 'cohort', name)
            pattern_tables.append(patterns)
            if db == 'eicu':
                timed = rows.assign(offset=pd.to_numeric(rows.diagnosisoffset, errors='coerce'))
                first = timed.groupby('cohort_patient_id').offset.min()
                first = cohort.cohort_patient_id.map(first)
                offset_tables.append({'cohort': name, 'match_scope': scope, 'patients_with_matching_diagnosis': int(rows.cohort_patient_id.nunique()), **offset_summary(first, len(cohort))})
        if db == 'eicu':
            require('apacheadmissiondx' in cohort, 'Missing apacheadmissiondx in Stage 01 cohort')
            labels = cohort.assign(apache_label=cohort.apacheadmissiondx.str.strip().replace('', '[missing]'))
            tab = summarize(labels, ['apache_label'], len(cohort))
            tab.insert(0, 'cohort', name)
            apache_tables.append(tab)
            # Cross-tabulate exact APACHE labels with the ICD category pattern.
            for scope, rows in [('any_match', ev), ('primary_match', ev[ev.is_primary])]:
                patterns = rows.groupby('cohort_patient_id').stroke_category.agg(lambda x: '|'.join(sorted(set(x))))
                cross = labels.assign(category_pattern=labels.cohort_patient_id.map(patterns).fillna('no_match'))
                cross = summarize(cross, ['apache_label', 'category_pattern'], len(cohort))
                cross.insert(0, 'match_scope', scope)
                cross.insert(0, 'cohort', name)
                apache_cross_tables.append(cross)
    outputs = {'icd_counts': code_tables, 'category_counts': cat_tables, 'multiplicity': multiple_tables, 'category_patterns': pattern_tables}
    if db == 'eicu':
        outputs['apache_admission_labels'] = apache_tables
        outputs['apache_icd_cross_tab'] = apache_cross_tables
        pd.DataFrame(offset_tables).to_csv(dst / 'eicu_diagnosis_timing.csv', index=False)
    for label, tables in outputs.items():
        pd.concat(tables, ignore_index=True).to_csv(dst / f'{db}_{label}.csv', index=False)
    return {'any_patients': len(broad), 'primary_patients': len(strict), 'excluded_nonprimary': len(broad)-len(strict), 'index_evidence_rows': len(evidence), 'unmapped_configured_codes': mapping.loc[mapping.stroke_category.eq('unmapped'), 'configured_code'].tolist()}


def admissiondx_audit(src, dst, root, chunksize):
    """Optional extra source: export verbatim APACHE admission diagnosis labels.

    Multiple labels may describe one patient; no automatic clinical adjudication.
    """
    broad = load_cohort(src / 'eicu_stroke_first_icu_stay_any.csv.gz')
    strict = load_cohort(src / 'eicu_stroke_first_icu_stay_primary.csv.gz')
    
    
    # Locate the admission diagnosis table regardless of filename case.
    supported_names = {
        "admissiondx.csv.gz",
        "admissiondx.csv",
        "admissiondx.parquet",
    }
    
    source = next(
        (
            path
            for path in sorted(root.iterdir())
            if path.is_file()
            and path.name.lower() in supported_names
        ),
        None,
    )
    
    
    require(source is not None, f'Missing admissiondx under {root}')
    cols = ['patientunitstayid', 'admitdxenteredoffset', 'admitdxpath', 'admitdxname', 'admitdxtext']
    if source.suffix == '.parquet':
        from pyarrow.parquet import ParquetFile
        parts = (batch.to_pandas().astype('string').fillna('') for batch in ParquetFile(source).iter_batches(batch_size=chunksize, columns=cols))
    else:
        parts = pd.read_csv(source, usecols=cols, dtype='string', keep_default_na=False, chunksize=chunksize)
    keep = [part.loc[part.patientunitstayid.isin(broad.patientunitstayid)] for part in parts]
    matched = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame(columns=cols)
    matched = matched.merge(broad[['patientunitstayid', 'cohort_patient_id', 'mortality']], on='patientunitstayid', how='inner', validate='many_to_one')
    matched.to_csv(dst / 'eicu_admissiondx_evidence.csv.gz', index=False)
    tables, coverage = [], []
    for name, cohort in [('any', broad), ('primary', strict), ('excluded_nonprimary', broad[broad.primary_matched_icd_codes.eq('')])]:
        rows = matched[matched.cohort_patient_id.isin(cohort.cohort_patient_id)]
        labels = summarize(rows, ['admitdxpath', 'admitdxname', 'admitdxtext'], len(cohort))
        labels.insert(0, 'cohort', name)
        tables.append(labels)
        times = rows.assign(offset=pd.to_numeric(rows.admitdxenteredoffset, errors='coerce')).groupby('cohort_patient_id').offset.min()
        coverage.append({'cohort': name, 'patients_with_admissiondx': int(rows.cohort_patient_id.nunique()), **offset_summary(cohort.cohort_patient_id.map(times), len(cohort))})
    pd.concat(tables, ignore_index=True).to_csv(dst / 'eicu_admissiondx_labels.csv', index=False)
    pd.DataFrame(coverage).to_csv(dst / 'eicu_admissiondx_coverage.csv', index=False)
    return str(source.resolve())

# Optional raw feature inventory
# source, observed clock, recorded clock, label fields, value/unit pairs.
# Missing optional sources are reported, not silently treated as zero coverage.
MIMIC = {
    'chartevents': ('icu', 'charttime', 'storetime', [('valuenum', 'valueuom'), ('value', 'valueuom')]),
    'labevents': ('hosp', 'charttime', 'storetime', [('valuenum', 'valueuom'), ('value', 'valueuom')]),
    'inputevents': ('icu', 'starttime', 'storetime', [('amount', 'amountuom'), ('rate', 'rateuom')]),
    'outputevents': ('icu', 'charttime', 'storetime', [('value', 'valueuom')]),
    'procedureevents': ('icu', 'starttime', 'storetime', [('value', 'valueuom')]),
}
EICU = {
    'lab': ('labresultoffset', 'labresultrevisedoffset', ['labname', 'labtypeid'], [('labresult', 'labmeasurenamesystem'), ('labresulttext', 'labmeasurenamesystem')]),
    'customlab': ('labotheroffset', None, ['labothername', 'labothertypeid'], [('labotherresult', None)]),
    'nursecharting': ('nursingchartoffset', 'nursingchartentryoffset', ['nursingchartcelltypevalname', 'nursingchartcelltypevallabel', 'nursingchartcelltypecat'], [('nursingchartvalue', None)]),
    'infusiondrug': ('infusionoffset', None, ['drugname'], [('drugrate', None), ('infusionrate', None), ('drugamount', None), ('volumeoffluid', None), ('patientweight', None)]),
    'intakeoutput': ('intakeoutputoffset', 'intakeoutputentryoffset', ['celllabel', 'cellpath'], [('cellvaluenumeric', None), ('cellvaluetext', None), ('intaketotal', None), ('outputtotal', None), ('dialysistotal', None), ('nettotal', None)]),
    'respiratorycharting': ('respchartoffset', 'respchartentryoffset', ['respchartvaluelabel', 'respcharttypecat'], [('respchartvalue', None)]),
    'respiratorycare': ('respcarestatusoffset', None, [], [('airwaytype', None), ('ventstartoffset', None), ('ventendoffset', None)]),
}
VITALS = ('vitalperiodic', 'vitalaperiodic')
CORE = {'chartevents', 'labevents', 'lab', 'customlab', 'nursecharting', *VITALS, 'patients', 'admissions', 'patient'}
# Regex matches are leads for manual validation, not accepted mappings.
CANDIDATES = {
    'PDW': r'\bpdw\b|platelet.{0,30}distribution|platelet.{0,20}width',
    'ANC': r'\banc\b|neutrophil|\bneut[s]?\b',
    'ALC': r'\balc\b|lymphocyte|\blymph[s]?\b',
    'Platelets': r'platelet|\bplt\b',
    'WBC': r'\bwbc\b|white blood|leukocyte',
    'RDW': r'\brdw\b|red cell distribution',
    'Albumin': r'albumin',
    'Blood_pressure': r'blood pressure|\bbp\b|systolic|diastolic|systemicmean|noninvasivemean|\bmap\b',
    'GCS': r'\bgcs\b|glasgow|eye opening|verbal response|motor response',
    'Height_weight': r'height|weight|\bbmi\b',
    'Respiratory': r'\bpao2\b|\bpo2\b|\bfio2\b|inspired o2|ventilat|intubat|airway',
    'Renal': r'creatinine|urine|dialysis',
    'Bilirubin': r'bilirubin',
    'Vasopressors': r'norepinephrine|noradrenaline|epinephrine|adrenaline|dopamine|dobutamine|vasopressin|phenylephrine',
}
FIELDS = ['database', 'source_table', 'itemid_or_type', 'label', 'label_context', 'value_field', 'unit', 'events_nonmissing', 'events_numeric', 'events_with_recorded_time', 'events_recorded_by_cutoff', 'patients_nonmissing', 'patients_numeric', 'cohort_patients', 'coverage_pct', 'patients_recorded_by_cutoff', 'patients_numeric_recorded_by_cutoff', 'recorded_coverage_pct']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def locate(root, name):
    files = defaultdict(list)
    for p in root.iterdir():
        if p.is_file():
            files[p.name.lower()].append(p)
    for ext in ('.csv.gz', '.csv', '.parquet'):
        matches = files.get(name.lower() + ext, [])
        if len(matches) > 1:
            raise ValueError(f'Ambiguous source: {matches}')
        if matches:
            return matches[0]
    raise FileNotFoundError(f'{name} under {root}')


def header(path):
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        names = pq.ParquetFile(path).schema_arrow.names
    else:
        names = pd.read_csv(path, nrows=0).columns
    mapping = {str(c).lower(): c for c in names}
    if len(mapping) != len(names):
        raise ValueError(f'Case-insensitive column collision: {path}')
    return mapping


def batches(path, names, size):
    mapping = header(path)
    missing = set(names) - set(mapping)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    original = [mapping[c] for c in dict.fromkeys(names)]
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        source = (x.to_pandas().astype('string') for x in pq.ParquetFile(path).iter_batches(batch_size=size, columns=original))
    else:
        source = pd.read_csv(path, usecols=original, chunksize=size, dtype='string', keep_default_na=False, na_values=[''])
    for part in source:
        part.columns = part.columns.str.lower()
        yield part


def num(x):
    y = pd.to_numeric(x, errors='coerce').astype(float)
    return y.where(np.isfinite(y))


def dates(x):
    return pd.to_datetime(x, errors='coerce', format='mixed')


def cohort(db, source, manifest):
    path = locate(source, db + '_stroke_first_icu_stay')
    if db == 'mimic':
        names = ['subject_id', 'hadm_id', 'stay_id', 'intime', 'outtime', 'in_hospital_mortality']
        sid, pid = 'stay_id', 'subject_id'
    else:
        names = ['patientunitstayid', 'uniquepid', 'unitdischargeoffset', 'in_hospital_mortality']
        sid, pid = 'patientunitstayid', 'uniquepid'
    c = pd.concat(batches(path, names, 250000), ignore_index=True)
    for key in (sid, pid):
        if c[key].isna().any() or c[key].duplicated().any():
            raise ValueError(f'{db}: invalid cohort key {key}')
    expected = manifest['databases'][db]
    mortality = num(c.in_hospital_mortality)
    if c.empty or len(c) != expected['included_patients'] or not mortality.isin([0, 1]).all() or mortality.sum() != expected['in_hospital_deaths']:
        raise ValueError(f'{db}: cohort does not agree with manifest')
    if db == 'mimic':
        c['admit'] = dates(c.intime)
        c['end'] = (dates(c.outtime) - c.admit).dt.total_seconds() / 60
    else:
        c['end'] = num(c.unitdischargeoffset)
    if not c.end.gt(0).all():
        raise ValueError(f'{db}: invalid ICU duration')
    c['audit_sid'] = c[sid]
    return c


def dictionary(root, group, size):
    path = locate(root / group, 'd_items' if group == 'icu' else 'd_labitems')
    names = ['itemid', 'label'] + (['linksto', 'unitname'] if group == 'icu' else [])
    d = pd.concat(batches(path, names, size), ignore_index=True)
    if d.itemid.duplicated().any():
        raise ValueError(f'Duplicate dictionary itemid: {path}')
    return d


def candidate_tags(label):
    return '|'.join(k for k, pattern in CANDIDATES.items() if re.search(pattern, label, re.I))


def audit(db, table, root, c, size, horizon_hours=48):
    # Each table is assigned to one rank. Cohort IDs are only used in memory.
    is_mimic = db == 'mimic'
    wide = table in VITALS
    dictionary_rows = []
    if is_mimic:
        group, clock, recorded, pairs = MIMIC[table]
        keys = ['subject_id', 'hadm_id'] + (['stay_id'] if group == 'icu' else [])
        label_fields = ['itemid']
        path = locate(root / group, table)
        d = dictionary(root, group, size)
        if group == 'icu':
            d = d.loc[d.linksto.str.lower().eq(table).fillna(False)]
        for r in d.itertuples(index=False):
            tag = candidate_tags(str(r.label))
            if tag:
                dictionary_rows.append([db, table, r.itemid, r.label, tag])
        labels = d.set_index('itemid').label.to_dict()
    else:
        keys = ['patientunitstayid']
        path = locate(root, table)
        if wide:
            clock, recorded, label_fields = 'observationoffset', None, []
            # Vital tables are wide; do not treat identifiers or clock as observations.
            excluded = {'patientunitstayid', 'observationoffset', 'vitalperiodicid', 'vitalaperiodicid'}
            pairs = [(x, None) for x in header(path) if x not in excluded]
        else:
            clock, recorded, label_fields, pairs = EICU[table]
    mapping = header(path)
    required = keys + [clock] + label_fields
    if set(required) - set(mapping):
        raise ValueError(f'{path}: required columns missing: {sorted(set(required)-set(mapping))}')
    available_pairs = [(v, u) for v, u in pairs if v in mapping]
    if not available_pairs:
        raise ValueError(f'{path}: no observation value fields')
    # Missing optional unit/recorded fields stay unknown; never fabricate units or timestamps.
    recorded = recorded if recorded in mapping else None
    names = required + ([recorded] if recorded else []) + [x for pair in available_pairs for x in pair if x and x in mapping]
    if table == 'lab' and 'labmeasurenameinterface' in mapping:
        names.append('labmeasurenameinterface')
    lookup = c[keys + ['audit_sid', 'end'] + (['admit'] if is_mimic else [])]
    if lookup.duplicated(keys).any():
        raise ValueError(f'{table}: ambiguous cohort join')
    ids = set(lookup[keys[0]])
    # Track distinct stays for observed and recorded-time coverage separately.
    aggregate = defaultdict(lambda: [0, 0, 0, 0, set(), set(), set(), set()])
    stats = dict(database=db, source_table=table, path=str(path), status='ok', scanned_rows=0,
                 linked_rows=0, in_icu_rows=0, outside_or_unknown_rows=0,
                 in_horizon_rows=0, after_horizon_in_icu_rows=0,
                 recorded_by_cutoff_rows=0, unknown_recorded_time_rows=0,
                 recorded_after_cutoff_rows=0, horizon_hours=horizon_hours,
                 missing_value_fields=[v for v, _ in pairs if v not in mapping], recorded_field=recorded,
                 source_bytes=path.stat().st_size)
    for chunk in batches(path, names, size):
        stats['scanned_rows'] += len(chunk)
        rows = chunk.loc[chunk[keys[0]].isin(ids)].merge(lookup, on=keys, how='inner', validate='many_to_one')
        stats['linked_rows'] += len(rows)
        if rows.empty:
            continue
        obs = (dates(rows[clock]) - rows.admit).dt.total_seconds() / 60 if is_mimic else num(rows[clock])
        rec = ((dates(rows[recorded]) - rows.admit).dt.total_seconds() / 60 if is_mimic else num(rows[recorded])) if recorded else pd.Series(np.nan, index=rows.index)
        # A measurement must fall within both the ICU stay and the horizon.
        # Do not impose a minimum or maximum ICU length of stay on the cohort.
        in_icu = obs.ge(0) & obs.le(rows.end)
        cutoff = rows.end.clip(upper=horizon_hours * 60)
        keep = in_icu & obs.le(cutoff)
        stats['in_icu_rows'] += int(in_icu.sum())
        stats['outside_or_unknown_rows'] += int((~in_icu).sum())
        stats['in_horizon_rows'] += int(keep.sum())
        stats['after_horizon_in_icu_rows'] += int((in_icu & ~keep).sum())
        stats['recorded_by_cutoff_rows'] += int((keep & rec.le(cutoff)).sum())
        stats['unknown_recorded_time_rows'] += int((keep & rec.isna()).sum())
        stats['recorded_after_cutoff_rows'] += int((keep & rec.gt(cutoff)).sum())
        rows = rows.loc[keep].copy()
        if rows.empty:
            continue
        rows['known_record'] = rec.loc[rows.index].notna()
        rows['record_by_cutoff'] = rec.loc[rows.index].le(cutoff.loc[rows.index])
        if is_mimic:
            rows['code'] = rows.itemid.fillna('')
            rows['label'] = rows.itemid.map(labels).fillna('unmapped_itemid')
            rows['context'] = ''
        elif label_fields:
            rows['label'] = rows[label_fields[0]].fillna('')
            rows['code'] = rows[label_fields[1]].fillna('') if table in ('lab', 'customlab') else ''
            contexts = label_fields[1:] if table not in ('lab', 'customlab') else []
            rows['context'] = rows[contexts].fillna('').agg(' | '.join, axis=1) if contexts else ''
            if table == 'lab' and 'labmeasurenameinterface' in rows:
                rows['context'] = 'interface_unit=' + rows.labmeasurenameinterface.fillna('')
        else:
            rows['label'] = rows['code'] = rows['context'] = ''
        for value, unit in available_pairs:
            part = rows.loc[rows[value].notna() & rows[value].str.strip().ne(''), ['audit_sid', 'code', 'label', 'context', 'known_record', 'record_by_cutoff']].copy()
            if part.empty:
                continue
            part['numeric'] = num(rows.loc[part.index, value]).notna()
            part['unit'] = rows.loc[part.index, unit].fillna('') if unit and unit in rows else ''
            if wide or not label_fields or (table == 'intakeoutput' and value.endswith('total')):
                part['label'] = value
                part['context'] = ''
            for key, g in part.groupby(['code', 'label', 'context', 'unit'], sort=False, dropna=False):
                a = aggregate[(*key, value)]
                a[0] += len(g); a[1] += int(g.numeric.sum())
                a[2] += int(g.known_record.sum()); a[3] += int(g.record_by_cutoff.sum())
                a[4].update(g.audit_sid); a[5].update(g.loc[g.numeric, 'audit_sid'])
                a[6].update(g.loc[g.record_by_cutoff, 'audit_sid'])
                a[7].update(g.loc[g.numeric & g.record_by_cutoff, 'audit_sid'])
    result = []
    for (code, label, context, unit, value), a in aggregate.items():
        result.append([db, table, code, label, context, value, unit, *a[:4], len(a[4]), len(a[5]), len(c), 100*len(a[4])/len(c), len(a[6]), len(a[7]), 100*len(a[6])/len(c)])
    stats['inventory_rows'] = len(result)
    return result, dictionary_rows, stats



def demographic_audit(db, table, root, c, size):
    """Count populated demographic fields; availability at time zero is not inferred."""
    if db == 'mimic':
        keys = ['subject_id'] if table == 'patients' else ['subject_id', 'hadm_id']
        fields = ['anchor_age', 'anchor_year', 'gender'] if table == 'patients' else ['race', 'marital_status', 'language', 'insurance']
        path = locate(root / 'hosp', table)
    else:
        keys = ['patientunitstayid']
        fields = ['age', 'gender', 'ethnicity', 'admissionheight', 'admissionweight']
        path = locate(root, table)
    mapping = header(path)
    present = [v for v in fields if v in mapping]
    lookup = c[keys + ['audit_sid']]
    seen = {v: set() for v in present}
    numeric_seen = {v: set() for v in present}
    counts = defaultdict(int); numeric_counts = defaultdict(int)
    scanned = linked = 0
    ids = set(lookup[keys[0]])
    for chunk in batches(path, keys + present, size):
        scanned += len(chunk)
        rows = chunk.loc[chunk[keys[0]].isin(ids)].merge(lookup, on=keys, validate='many_to_one')
        linked += len(rows)
        for v in present:
            ok = rows[v].notna() & rows[v].str.strip().ne('')
            numeric = num(rows[v]).notna() & ok
            counts[v] += int(ok.sum()); numeric_counts[v] += int(numeric.sum())
            seen[v].update(rows.loc[ok, 'audit_sid']); numeric_seen[v].update(rows.loc[numeric, 'audit_sid'])
    result = [[db, table, '', v, 'static_field; availability unverified', v, '', counts[v], numeric_counts[v], 0, 0,
               len(seen[v]), len(numeric_seen[v]), len(c), 100*len(seen[v])/len(c), 0, 0, np.nan] for v in present]
    return result, [], dict(database=db, source_table=table, path=str(path), status='ok', scanned_rows=scanned,
                            linked_rows=linked, missing_value_fields=[v for v in fields if v not in present],
                            inventory_rows=len(result), recorded_field=None)

# ---------------------------------------------------------------------------
# Single Stage 01 entry point and run publication
# ---------------------------------------------------------------------------

def mpi_context():
    try:
        from mpi4py import MPI
    except ImportError:
        if any(int(os.environ.get(k, "1")) > 1 for k in
               ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE")) or "PMIX_RANK" in os.environ:
            raise RuntimeError("MPI launch requires mpi4py in the active environment")
        return None, 0, 1
    comm = MPI.COMM_WORLD
    return comm, comm.Get_rank(), comm.Get_size()


def run_icd_audit(staged, output, config, manifest, args):
    dst = staged / "01a_icd_audit"
    dst.mkdir()
    results = {db: audit_database(db, staged, dst, config, manifest)
               for db in manifest["databases"]}
    admission_source = None
    if args.include_admissiondx:
        admission_source = admissiondx_audit(staged, dst, args.eicu_root, args.chunksize)
    combined = pd.concat([
        pd.read_csv(dst / f"{db}_category_counts.csv").assign(database=db)
        for db in results
    ], ignore_index=True)
    combined.to_csv(dst / "01a_category_comparison.csv", index=False)
    pd.concat([pd.read_csv(dst / f"{db}_stroke_type_counts.csv") for db in results],
              ignore_index=True).to_csv(dst / "01a_stroke_type_comparison.csv", index=False)
    report = {
        "input": str(output), "stage01_manifest_sha256": sha(staged / "01_cohort_manifest.json"),
        "icd_sha256": manifest["icd_sha256"], "script_sha256": manifest["script_sha256"],
        "admissiondx_source": admission_source, "databases": results,
        "notes": ["Counts are unique patients within each group; categories and codes can overlap.",
                  "Stroke types are disjoint within each phenotype; mixed means codes from both types, not clinical adjudication.",
                  "Offsets are documentation times, not disease onset.",
                  "APACHE labels require clinical review; no automatic exclusion."]
    }
    (dst / "01a_audit_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def feature_tasks(jobs):
    tasks = []
    for db, root in jobs:
        names = (*MIMIC, "patients", "admissions") if db == "mimic" else (*EICU, *VITALS, "patient")
        tasks.extend((db, t, root) for t in names)
    return tasks


def scan_features(tasks, staged, manifest, args, rank, size):
    local, cohorts = [], {}
    for db, name, root in tasks[rank::size]:
        try:
            if db not in cohorts:
                cohorts[db] = cohort(db, staged, manifest)
            print(f"[rank {rank}] {db}/{name}: scanning", flush=True)
            if name in ("patients", "admissions", "patient"):
                result = demographic_audit(db, name, root, cohorts[db], args.chunksize)
            else:
                result = audit(db, name, root, cohorts[db], args.chunksize, args.horizon_hours)
            local.append(result)
        except Exception as exc:
            local.append(([], [], dict(database=db, source_table=name,
                         status="missing_optional" if isinstance(exc, FileNotFoundError) and name not in CORE else "error",
                         error=str(exc))))
            print(f"[rank {rank}] {db}/{name}: {exc}", flush=True)
    return local


def write_feature_audit(staged, manifest, results, args, size):
    dst = staged / "01b_feature_availability"
    dst.mkdir()
    inventory = pd.DataFrame([row for r in results for row in r[0]], columns=FIELDS).sort_values(FIELDS[:7])
    inventory["candidate_groups"] = (inventory.label + " " + inventory.label_context).map(candidate_tags)
    dictionary_hits = pd.DataFrame([row for r in results for row in r[1]],
                                   columns=["database", "source_table", "itemid", "label", "candidate_groups"])
    sources = sorted((r[2] for r in results), key=lambda x: (x["database"], x["source_table"]))
    inventory.to_csv(dst / "01b_feature_inventory.csv", index=False)
    inventory.loc[inventory.candidate_groups.ne("")].to_csv(dst / "01b_candidate_features.csv", index=False)
    dictionary_hits.sort_values(["database", "source_table", "itemid"]).to_csv(dst / "01b_mimic_dictionary_candidates.csv", index=False)
    pd.DataFrame(sources).to_csv(dst / "01b_source_audit.csv", index=False)
    report = dict(stage01_manifest_sha256=sha(staged / "01_cohort_manifest.json"),
                  script_sha256=manifest["script_sha256"], mpi_ranks=size,
                  chunksize=args.chunksize, horizon_hours=args.horizon_hours,
                  observation_interval="0 to min(horizon, actual ICU exit); point/start timestamps only",
                  coverage_definition="Observed nonmissing values, separate recorded-clock counts; sources without recorded clocks remain unverified; static field availability unverified",
                  limitations="Inventory only: interval end/total fields and categorical content require separate leakage audit before use as predictors; recorded timestamps are source-specific proxies, not proof of clinical availability",
                  cohort_counts={db: v["included_patients"] for db, v in manifest["databases"].items()},
                  sources=sources, complete=all(x["status"] == "ok" for x in sources))
    (dst / "01b_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return "error" if any(s["status"] == "error" for s in sources) else (
        "complete" if report["complete"] else "missing_optional")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icd", type=Path, default=Path(__file__).with_name("icd_codes.json"))
    parser.add_argument("--mimic-root", type=Path, default=DATABASE_ROOT / "mimic-iv-3_1")
    parser.add_argument("--eicu-root", type=Path, default=DATABASE_ROOT / "eicu-2_0")
    parser.add_argument("--database", choices=("all", "mimic", "eicu"), default="all")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--max-icu-days", type=float, default=0, help="Inclusive LOS cap; 0 disables it")
    parser.add_argument("--diagnosis-mode", choices=("any", "primary"), default="primary")
    parser.add_argument("--chunksize", type=int, default=250000)
    parser.add_argument("--include-admissiondx", action="store_true", help="Optional eICU APACHE admissiondx scan")
    parser.add_argument("--feature-inventory", action="store_true", help="Optional raw-table feature inventory (primary cohort only)")
    parser.add_argument("--horizon-hours", type=float, default=48, help="Observation horizon for optional inventory only")
    args = parser.parse_args()
    if not math.isfinite(args.max_icu_days) or args.max_icu_days < 0 or args.chunksize < 1:
        parser.error("Use a finite nonnegative LOS cap and a positive chunk size.")
    if not math.isfinite(args.horizon_hours) or args.horizon_hours <= 0:
        parser.error("--horizon-hours must be finite and positive")
    if args.include_admissiondx and args.database == "mimic":
        parser.error("--include-admissiondx requires eICU")
    if args.feature_inventory and args.diagnosis_mode != "primary":
        parser.error("--feature-inventory requires primary diagnosis mode")
    if args.feature_inventory and int(pd.__version__.split(".")[0]) < 2:
        parser.error("Feature inventory requires pandas >= 2")
    args.output = args.output.resolve()
    comm, rank, size = mpi_context()
    jobs = [(db, root) for db, root in (("mimic", args.mimic_root), ("eicu", args.eicu_root))
            if args.database in ("all", db)]
    tasks = feature_tasks(jobs) if args.feature_inventory else []
    max_ranks = max(len(jobs), len(tasks))
    if size > max_ranks:
        parser.error(f"Use at most {max_ranks} MPI ranks for the requested operations")

    setup = None
    if rank == 0:
        staged = None
        try:
            if args.output.exists():
                raise FileExistsError(f"Choose a new run directory: {args.output}")
            config_bytes = args.icd.read_bytes()
            config = json.loads(config_bytes.decode("utf-8-sig"))
            for db, _ in jobs:
                stroke_type_lookup(db, load_codes(config, db))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            staged = Path(tempfile.mkdtemp(prefix=".p6_stage01_", dir=args.output.parent))
            setup = (str(staged), config_bytes, None)
        except Exception:
            if staged is not None:
                shutil.rmtree(staged, ignore_errors=True)
            setup = (None, None, traceback.format_exc())
    if comm is not None:
        setup = comm.bcast(setup, root=0)
    stage_path, config_bytes, error = setup
    if error:
        raise RuntimeError(error)
    staged = Path(stage_path)
    config = json.loads(config_bytes.decode("utf-8-sig"))

    # Cohort rules and filenames are retained from the original builder.
    results, errors = {}, []
    for db, root in jobs[rank::size]:
        try:
            print(f"[rank {rank}] {db}: building cohort", flush=True)
            results[db] = build(db, root, load_codes(config, db), args.max_icu_days or None,
                                args.chunksize, staged, args.diagnosis_mode)
        except Exception:
            errors.append(f"{db}: {traceback.format_exc()}")
    gathered = comm.gather((results, errors), root=0) if comm is not None else [(results, errors)]
    state = None
    if rank == 0:
        try:
            failures = [err for _, errs in gathered for err in errs]
            if failures:
                raise RuntimeError("\n".join(failures))
            manifest = {
                "index_policy": "first_recorded_icu_before_icd_los_and_outcome",
                "diagnosis_mode": args.diagnosis_mode,
                "stroke_type_policy": {
                    "any": "classify all configured matching ICD codes on index encounter/stay",
                    "primary": "classify configured primary matching ICD codes on index encounter/stay",
                    "mixed": "retain patients with both ischemic and hemorrhagic codes in scope; no adjudication",
                    "role": "cohort stratification metadata; not automatically a model predictor",
                },
                "max_icu_days": args.max_icu_days or None,
                "mpi_ranks": size,
                "icd_sha256": hashlib.sha256(config_bytes).hexdigest(),
                "script_sha256": sha(Path(__file__)),
                "databases": {db: result for part, _ in gathered for db, result in part.items()}
            }
            (staged / "icd_codes_used.json").write_bytes(config_bytes)
            (staged / "01_cohort_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print("[rank 0] ICD cohort audit", flush=True)
            run_icd_audit(staged, args.output, config, manifest, args)
            state = (manifest, None)
        except Exception:
            state = (None, traceback.format_exc())
            shutil.rmtree(staged, ignore_errors=True)
    if comm is not None:
        state = comm.bcast(state, root=0)
    manifest, error = state
    if error:
        raise RuntimeError(error)

    # Raw feature discovery is deliberately opt-in: Stage 02a audits extracted
    # events at the actual landmarks in the routine experimental pipeline.
    feature_results = []
    if args.feature_inventory:
        local = scan_features(tasks, staged, manifest, args, rank, size)
        gathered = comm.gather(local, root=0) if comm is not None else [local]
        if rank == 0:
            feature_results = [r for part in gathered for r in part]

    final_error = None
    if rank == 0:
        try:
            status = write_feature_audit(staged, manifest, feature_results, args, size) if args.feature_inventory else "not_requested"
            report = dict(cohort_manifest_sha256=sha(staged / "01_cohort_manifest.json"),
                          icd_audit="complete", admissiondx_requested=args.include_admissiondx,
                          feature_inventory=status,
                          feature_inventory_horizon_hours=args.horizon_hours if args.feature_inventory else None)
            (staged / "01_run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if args.output.exists():
                raise FileExistsError(args.output)
            staged.rename(args.output)
            for db, result in manifest["databases"].items():
                print(f"{db}: any={result['any_icd_patients']}, primary={result['primary_icd_patients']}, "
                      f"selected={result['included_patients']}, deaths={result['in_hospital_deaths']}", flush=True)
                print(f"{db}: " + ", ".join(
                    f"{kind}={v['patients']} (deaths={v['deaths']})"
                    for kind, v in result["stroke_type_counts"].items()), flush=True)
            print(f"ICD audit: complete; feature inventory: {status}; output: {args.output}", flush=True)
            if status == "error":
                final_error = "Optional feature inventory incomplete; cohort/ICD outputs are valid. Inspect 01b_feature_availability/01b_source_audit.csv."
        except Exception:
            final_error = traceback.format_exc()
            shutil.rmtree(staged, ignore_errors=True)
    if comm is not None:
        final_error = comm.bcast(final_error, root=0)
    if final_error:
        raise RuntimeError(final_error)


if __name__ == "__main__":
    main()
