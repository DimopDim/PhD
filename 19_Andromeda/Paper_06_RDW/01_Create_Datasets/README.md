# Paper 06 — Hematological Biomarkers and Clinical Severity in ICU Stroke Patients

## Overview

This repository contains a staged Python pipeline for constructing harmonized longitudinal datasets from MIMIC-IV v3.1 and eICU-CRD v2.0 to support the investigation of in-hospital mortality in ICU patients with stroke. The pipeline combines hematological biomarkers, neurological assessment, demographic characteristics and first-day organ dysfunction scores at successive ICU prediction landmarks.

This README documents the 18 dataset-construction scripts, from cohort selection through aligned and one-hot-encoded mortality datasets. Model training and evaluation are outside its scope.

## Pipeline architecture

```mermaid
flowchart TD
    A[01: Cohort selection] --> B[02: Event extraction]
    B --> C[03a: Laboratory harmonization]
    C --> D[04a: Cumulative laboratory windows]
    D --> E[04b: GCS integration]
    E --> F[04c: Original demographics and BMI]
    F --> G[04c: BMI audit]
    E --> H[04c: Revised demographics and BMI]
    H --> I[04d1: MIMIC first-day SOFA]
    H --> J[04d2: eICU day-one SOFA approximation]
    I --> K[05: Mortality labels]
    J --> K
    K --> L[05b: Expanded clinical panel]
    L --> M[05c: Schema alignment]
    M --> N[05d: Race audit]
    M --> O[05e: Race harmonization]
    M --> P[05f: Gender audit]
    O --> Q[05g: Gender validation and dictionary]
    O --> R[05h: One-hot encoding]
    Q --> R
```

The original and revised demographic stages are alternative implementations; the audit is diagnostic, not a required transformation. Both SOFA scripts accept a configurable demographic input directory.

## Script descriptions

| Script | Purpose | Main output directory under `data/` |
| --- | --- | --- |
| `01_build_p6_cohorts.py` | Select one index ICU stay per patient and define in-hospital mortality. | `01_cohorts/` |
| `02_extract_p6_events.py` | Extract numeric observations and preserve measurement and availability timestamps. | `02_raw_events/` |
| `03a_harmonize_p6_labs.py` | Map six laboratory concepts and standardize units. | `03a_harmonized_labs_v2/` |
| `04a_build_lab_windows.py` | Generate cumulative laboratory summaries and derived biomarkers. | `04a_lab_windows/` |
| `04b_add_gcs.py` | Add cumulative Glasgow Coma Scale summaries. | `04b_gcs_windows/` |
| `04c_add_demographics.py` | Add age, recorded sex and initial admission BMI. | `04c_demographics_windows/` |
| `04c_audit_bmi.py` | Investigate BMI availability, units, timing and extreme values without modifying existing outputs. | `04c_bmi_audit/` |
| `04c_rebuild_bmi.py` | Reconstruct demographics using expanded BMI extraction and daily-weight fallback. | Configurable (`--output`) |
| `04d1_mimic_sofa.py` | Attach MIMIC first-day SOFA from a supplied export. | `04d1_mimic_sofa/` |
| `04d2_eicu_sofa.py` | Compute and attach an approximate eICU day-one SOFA. | `04d2_eicu_sofa/` |
| `05_build_mortality_windows.py` | Attach mortality labels and audit SOFA completeness. | `05_mortality_windows/` |
| `05b_build_clinical_windows.py` | Expand the clinician-selected clinical panel and attach hospital identifiers, race and ICU LOS. | `05b_clinical_mortality_windows/` |
| `05c_align_mortality_windows.py` | Sort rows and enforce identical column order. | `05b_clinical_mortality_windows/` |
| `05d_race_analysis.py` | Audit source race categories and patient-level consistency. | Console only |
| `05e_race_harmonization.py` | Map race to six shared categories and save a dictionary. | `05b_clinical_mortality_windows/` |
| `05f_gender_analysis.py` | Audit gender categories, missingness and consistency. | Console only |
| `05g_gender_harmonization.py` | Validate gender and save a fixed encoding dictionary; leave datasets unchanged. | `05b_clinical_mortality_windows/` |
| `05h_one_hot_encoding.py` | Encode race and gender and verify identical final schemas. | `05b_clinical_mortality_windows/` |

### Stage 01 — Cohort construction

The first recorded ICU stay is identified before applying diagnosis, length-of-stay and outcome eligibility criteria. Patients with a configured stroke ICD code on a later stay only are not substituted into the cohort. Ambiguous first stays are excluded rather than arbitrarily selected. MIMIC diagnoses are matched at hospital-admission level; eICU diagnoses are matched at unit-stay level. The default inclusive ICU length-of-stay cap is 10 days (240 hours); `--max-icu-days 0` disables the cap. Nonpositive or invalid durations and unknown mortality outcomes are excluded. Mortality is encoded as 0 (alive) or 1 (expired), based on hospital discharge outcome, not ICU discharge outcome.

Outputs include database-specific `*_stroke_first_icu_stay.csv.gz`, `*_index_audit.csv.gz`, the ICD configuration used and `01_cohort_manifest.json`.

### Stage 02 — Clinical event extraction

MIMIC sources: `chartevents`, `labevents`. eICU sources: `lab`, `customlab`, `nursecharting`, `vitalperiodic`, `vitalaperiodic`. Numeric observations are restricted to the first 48 hours after ICU admission or an earlier applicable ICU/hospital exit or death boundary. Measurement offsets and availability offsets are retained separately. Where recording timestamps exist, availability is the later of measurement and recording time; missing recording times remain unknown. Sources without a recording-time field use observation time as a proxy. The script writes per-source compressed event tables, `cohort_summary.csv.gz` and `02_raw_event_manifest.json`.

### Stage 03a — Laboratory harmonization

The registry `lab_mapping.csv` specifies exact source identifiers and labels for six laboratory concepts. Units are normalized and converted to the targets below. Unknown, conflicting or unsupported units are rejected; RDW measured in fL is not treated as RDW-CV. Outputs per database include `labs.csv.gz`, `unit_audit.csv` and `coverage.csv`, with a stage-level manifest.

| Concept | Harmonized unit |
| --- | --- |
| Red cell distribution width (RDW) | % |
| Albumin | g/dL |
| White blood cell count (WBC) | cells/µL |
| Platelet count | cells/µL |
| Lymphocyte percentage | % |
| Neutrophil percentage | % |

### Stage 04a — Cumulative laboratory windows

Sixteen landmarks are defined at 3-hour intervals: 3, 6, 9, …, 48 hours. Each window starts at ICU admission and includes only measurements available by its landmark. A stay is eligible only when its actual observation end is strictly later than that landmark. The eligible population can therefore decrease over time.

For each landmark, four statistics (`min`, `median`, `mean`, `max`) are calculated per input concept. The derived biomarkers are then calculated separately from the corresponding summary statistics:

| Biomarker | Calculation |
| --- | --- |
| ANC — absolute neutrophil count | WBC × neutrophil percentage / 100 |
| ALC — absolute lymphocyte count (intermediate) | WBC × lymphocyte percentage / 100 |
| NLR — neutrophil-to-lymphocyte ratio | ANC / ALC |
| PLR — platelet-to-lymphocyte ratio | Platelets / ALC |
| RAR — RDW-to-albumin ratio | RDW / Albumin |

The 32 exported laboratory predictors are four summaries each of WBC, Platelets, RDW, Albumin, ANC, NLR, PLR and RAR. ALC and the differential percentages are intermediate inputs rather than separate exported predictors. Ratios are computed from summary statistics, not from paired measurement-level ratios; zero denominators produce missing values. Outputs: `lab_windows.csv.gz`, `coverage_by_landmark.csv` and `04a_manifest.json`.

### Stage 04b — Glasgow Coma Scale

For MIMIC, total GCS is reconstructed from eye, verbal and motor components recorded at the same measurement offset and available by the landmark. Repeated component observations are summarized by their median; incomplete component sets are excluded. For eICU, the recorded `GCS Total` is used. Valid integer component/total ranges are checked before calculating `GCS_min`, `GCS_median`, `GCS_mean` and `GCS_max`. Outputs: `lab_gcs_windows.csv.gz`, `gcs_coverage.csv` and `04b_manifest.json`.

### Stage 04c — Demographics and BMI

The original script adds `age`, `sex` and `BMI`. MIMIC BMI uses the earliest available valid admission height and weight, converting imperial units to SI where necessary; both measurements must be available by the landmark. eICU BMI uses admission height and weight, assumed available at ICU admission. Height and weight are not exported as separate predictors.

The audit script reconstructs the original BMI values, verifies them against saved outputs, inventories anthropometric items and units, and reports missingness and extreme values. An optional scan of original MIMIC `chartevents` investigates timing-related exclusions. It does not overwrite the demographic dataset.

The revised script reads original MIMIC anthropometric events, resolves missing units from the item dictionary or specified item label where applicable, and prefers an available in-range admission BMI. If unavailable, it uses the first available in-range daily-weight BMI (item 224639). Default BMI screening range: 10–100 kg/m², configurable with `--bmi-min` and `--bmi-max`.

Optional modes:
- `--include-pre-icu`: permits admission anthropometry from the same hospitalization before ICU admission.
- `--full-stay-height`: uses retrospective median height (100–250 cm) across the entire ICU stay. This can incorporate height measurements documented after the prediction landmark; it is **not strictly prospective**. Use only as an explicitly reported retrospective assumption or sensitivity analysis.

Both demographic implementations produce `lab_gcs_demo_windows.csv.gz`, `demographics_coverage.csv` and `04c_manifest.json`. Additional audit/review files are generated for quality control.

### Stage 04d — First-day SOFA

**MIMIC (04d1):** imports an existing first-day SOFA export and links it by stay identifier, validating patient/admission identifiers when present. Scores must be integers in the range 0–24. An optional `--hourly-at-24h` mode selects the rolling score from the last completed hour at the 24-hour cutoff. SOFA is missing before 24 hours and remains fixed at subsequent eligible landmarks.

**eICU (04d2):** approximates day-one SOFA using `apacheApsVar`, `apachePredVar`, `respiratoryCare` and the minimum platelet count available at the 24-hour landmark. Six organ components are calculated (respiratory, neurological, liver, renal, cardiovascular and coagulation). The total is exported only when all six components are available; partial scores are retained in a local audit file, not used as total SOFA. The cardiovascular component is MAP-only, dialysis receives four renal points, and severe oxygenation impairment without documented respiratory support is left unscored. Consequently, this approximation is not equivalent to a fully reconstructed standard SOFA score or necessarily comparable to the MIMIC export. Availability at 24 hours is an assumption for the day-one variables.

Both scripts produce `lab_gcs_demo_sofa_windows.csv.gz`, `sofa_coverage.csv` and a database-specific manifest.


### Stage 05 — Labeled mortality windows

Combines the database-specific SOFA-enriched tables with the mortality label from Stage 02. Each eligible landmark inherits the same binary in-hospital mortality outcome for its index stay. Validates upstream SHA-256 lineage, unchanged predictor values, unique landmark keys, binary labels and the absence of SOFA before 24 hours. The day-one score must remain unchanged at later landmarks. For eICU, the six component scores, complete totals and partial totals are independently checked at 24 hours.

Outputs: `mortality_windows.csv.gz` and `landmark_summary.csv` per database, `05_manifest.json`, and eICU-specific `sofa_components_24h.csv` and `sofa_completeness_24h.csv`.

### Stage 05b — Expanded clinician-selected clinical panel

Extends the initial biomarker dataset with clinician-selected observations rather than replacing the biomarkers with severity scores alone. The embedded mapping is derived from `feature_mapping_76.csv` and restricted to the selected panel. It uses MIMIC `labevents` and `chartevents`, eICU `lab` and `nursecharting`, and harmonized differential counts from Stage 03a. Previously computed WBC, platelet, RDW, albumin, GCS and biomarker summaries are retained under the common naming scheme.

The 49 clinical concepts and four derived biomarkers (ANC, NLR, PLR, RAR) each have four cumulative statistics: `Max`, `Mean`, `Median`, `Min`. Events must have valid measurement and availability offsets within the first 48 hours, and only events available by each landmark contribute to its summaries. Existing eligible landmark rows are preserved.

<details>
<summary>Full clinical concept list (source column naming)</summary>

- `Alanine_Aminotransferase_(ALT)`
- `Albumin`
- `Ammonia`
- `Anion_Gap`
- `Arterial_Blood_Pressure_diastolic_(mmHg)`
- `Arterial_Blood_Pressure_mean_(mmHg)`
- `Arterial_Blood_Pressure_systolic_(mmHg)`
- `Asparate_Aminotransferase_(AST)`
- `Base_Excess`
- `Bicarbonate`
- `BUN`
- `C_Reactive_Protein_(CRP)`
- `Central_Venous_Pressure_(mmHg)`
- `Chloride`
- `Chloride_(serum)`
- `CK_(CPK)`
- `CK-MB`
- `Creatinine`
- `Differential-Lymphs`
- `Differential-Neuts`
- `Fibrinogen`
- `GCS`
- `Glucose_finger_stick_(range_70-100)`
- `Heart_Rate_(bpm)`
- `Hemoglobin`
- `INR(PT)`
- `Inspired_O2_Fraction`
- `Lactate`
- `LDH`
- `MCH`
- `MCHC`
- `MCV`
- `Non_Invasive_Blood_Pressure_diastolic_(mmHg)`
- `Non_Invasive_Blood_Pressure_mean_(mmHg)`
- `Non_Invasive_Blood_Pressure_systolic_(mmHg)`
- `O2_saturation_pulseoxymetry_(%)`
- `Platelet_Count`
- `pO2`
- `Potassium`
- `PT`
- `PTT`
- `RDW`
- `Respiratory_Rate_(insp/min)`
- `Sodium`
- `Temperature_Fahrenheit_(F)`
- `Total_Bilirubin`
- `Troponin-T`
- `White_Blood_Cells`
- `Glucose`

</details>

Unit handling includes ammonia (mass to molar concentration), CRP (mg/dL to mg/L), troponin-T (ng/L or pg/mL to ng/mL) and inspired oxygen fraction (fraction to percentage). Unlike Stage 03a, Stage 05b accepts missing units according to mapped native conventions; these assumptions should be reviewed using `source_audit.csv`. `Chloride_(serum)` has a MIMIC-only mapping and is retained as an entirely missing feature in eICU, rather than silently removed or imputed.

Age, recorded sex (renamed `gender`), race, BMI and SOFA are retained. MIMIC race comes from hospital admissions; eICU ethnicity is renamed `race`. Hospital encounter IDs and total ICU LOS in days (`los`) are joined from the native cohort data. **Total ICU LOS is retrospective outcome metadata, not remaining LOS or a valid mortality predictor at the landmark.** Exclude it and the identifiers from mortality model inputs.

Outputs: `05b_clinical_mortality_windows/{mimic,eicu}/mortality_windows.csv.gz`, `feature_coverage.csv`, `source_audit.csv`, plus `predictor_columns.json` and `05b_manifest.json` at the stage root.

### Stage 05c — Cross-database alignment

Checks the original CSV headers for duplicate columns, requires identical feature sets, rejects missing or duplicate composite keys, and sorts by `patient_id`, `stay_id`, `landmark_hours`. Uses MIMIC's middle-column order as the reference; places identifiers, landmark, age, gender and race first, and `los`, `in_hospital_mortality` last. Reads values as strings to preserve their original representation. No rows or columns are dropped. Writes `mortality_windows_aligned.csv.gz` for each database.

### Stages 05d–05e — Race analysis and harmonization

Stage 05d reports raw race categories, unique patient counts, landmark row counts, percentages and within-patient consistency; it compares common and database-specific categories without modifying files.

Stage 05e maps 33 predefined MIMIC source categories and seven eICU source categories (including the empty string) into six common categories:

| Shared category | eICU source value |
| --- | --- |
| `WHITE` | Caucasian |
| `BLACK` | African American |
| `ASIAN` | Asian |
| `HISPANIC_LATINO` | Hispanic |
| `NATIVE_AMERICAN` | Native American |
| `OTHER_UNKNOWN` | Other/Unknown or empty |

MIMIC uses explicit source-label groups in the script. Unmapped values cause an error; they are not automatically assigned to `OTHER_UNKNOWN`. The mapping preserves row counts, column counts and order, and requires consistent race per patient. Writes `mortality_windows_harmonized.csv.gz` and `race_dictionary.json`. These are database-recorded administrative categories, not biological classifications; the broad `OTHER_UNKNOWN` group combines heterogeneous and missing categories.

### Stages 05f–05g — Gender analysis and validation

Stage 05f audits the aligned datasets, including missing-value markers, patient-level consistency and database-specific values. It does not modify data. Stage 05g reads the race-harmonized tables, validates MIMIC `M`/`F` and eICU `M`/`F`/empty, and saves `gender_dictionary.json`. Empty eICU values map to missing in the dictionary; unexpected categories cause an error. Despite its filename, Stage 05g does not rewrite the datasets.

### Stage 05h — Fixed one-hot encoding

Reads the harmonized tables and both dictionaries. Replaces `gender` and `race` with eight fixed `uint8` indicator columns, using the same vocabulary and order in both databases.

| Input | Encoding |
| --- | --- |
| Gender M | `gender_M=1`, `gender_F=0` |
| Gender F | `gender_M=0`, `gender_F=1` |
| Missing gender | Both indicators zero |
| Race | Exactly one of the six `race_*` indicators equals 1 |

The six race indicators follow the category order listed above. No reference category is dropped. Unknown categories are rejected. The script verifies row counts, key preservation, all non-categorical values and identical ordered schemas. It saves `mortality_windows_encoded.csv.gz` per database and `encoded_column_order.json` at the stage root. The latter contains the complete column order, including identifiers and outcomes, not only predictors. No clinical missing-value imputation is applied.

## Requirements and configuration

- Python 3 with `pandas >= 2`, `numpy` and `pyarrow` (for Parquet input).
- Authorized local copies of MIMIC-IV v3.1 and eICU-CRD v2.0 from [PhysioNet](https://physionet.org/).
- `icd_codes.json` containing database-specific ICD-9 and ICD-10 lists, with keys `mimic`, `eicu`, and nested keys `9`, `10`.
- `lab_mapping.csv` beside the harmonization script, with columns `database`, `source_table`, `source_itemid`, `source_variable`, `concept`, `target_unit`.
- An existing MIMIC first-day SOFA export (CSV, compressed CSV or Parquet); this pipeline does not generate the original export.

```bash
python -m pip install 'pandas>=2' numpy pyarrow
```

The raw database readers support `.csv`, `.csv.gz` and `.parquet`. MIMIC input must retain its `hosp/` and `icu/` subdirectories. eICU tables are expected directly under the eICU root. The ICD registry, laboratory mapping and SOFA export are required supporting inputs and are not among the 18 scripts documented here.

## Example execution

Run from the directory containing the scripts. Replace the example paths with local paths. Stages 01–05b require new output directories; use a separate run directory for each experiment. The example uses the revised, landmark-aware BMI implementation without retrospective full-stay height.

```bash
RUN=/path/to/p6_run
MIMIC=/path/to/mimic-iv-3_1
EICU=/path/to/eicu-2_0
SOFA=/path/to/first_day_sofa.csv.gz

python 01_build_p6_cohorts.py --icd icd_codes.json \
  --mimic-root "$MIMIC" --eicu-root "$EICU" --output "$RUN/data/01_cohorts"
python 02_extract_p6_events.py --cohort-dir "$RUN/data/01_cohorts" \
  --mimic-root "$MIMIC" --eicu-root "$EICU" --output "$RUN/data/02_raw_events"
python 03a_harmonize_p6_labs.py --raw-dir "$RUN/data/02_raw_events" \
  --output "$RUN/data/03a_harmonized_labs_v2"
python 04a_build_lab_windows.py --run-dir "$RUN" --mimic-root "$MIMIC"
python 04b_add_gcs.py --run-dir "$RUN"

# Original BMI implementation and optional diagnostic audit
python 04c_add_demographics.py --run-dir "$RUN"
python 04c_audit_bmi.py --run-dir "$RUN" --mimic-root "$MIMIC"

# Revised BMI implementation (alternative to original)
DEMO="$RUN/data/04c_demographics_windows_v2"
python 04c_rebuild_bmi.py --run-dir "$RUN" --mimic-root "$MIMIC" --output "$DEMO"

# Database-specific SOFA integration
python 04d1_mimic_sofa.py --run-dir "$RUN" --stage04c-dir "$DEMO" --first-day-sofa "$SOFA"
python 04d2_eicu_sofa.py --run-dir "$RUN" --stage04c-dir "$DEMO" --eicu-root "$EICU"

python 05_build_mortality_windows.py --run-dir "$RUN" --stage04c-dir "$DEMO"
python 05b_build_clinical_windows.py --run-dir "$RUN" --mimic-root "$MIMIC"

# Set BASE_DIR in scripts 05c–05h to "$RUN/data/05b_clinical_mortality_windows" first.
python 05c_align_mortality_windows.py
python 05d_race_analysis.py
python 05e_race_harmonization.py
python 05f_gender_analysis.py
python 05g_gender_harmonization.py
python 05h_one_hot_encoding.py
```

The SOFA scripts default to `04c_demographics_windows_v3_full_stay_height` if no `--stage04c-dir` is supplied. Pass the directory explicitly to avoid accidentally mixing BMI variants. Most dual-database stages support `--database all|mimic|eicu`; chunked extraction stages support `--chunksize`. Run any script with `--help` for its supported arguments.

Stages 05c–05h use a hard-coded `BASE_DIR` pointing to the author's `runs/no_los_cap/data/05b_clinical_mortality_windows` directory; edit this constant in each script before running elsewhere. For the no-LOS-cap cohort, explicitly pass `--max-icu-days 0` in Stage 01. The later scripts can overwrite their named derived outputs; the original input files are retained.

## Dataset representation

At the end of Stage 04d, each database has a separate longitudinal predictor table keyed by `patient_id`, `stay_id` and `landmark_hours`:

| Predictor group | Number of columns |
| --- | ---: |
| Measured hematological/laboratory summaries | 16 |
| Derived biomarker summaries | 16 |
| GCS summaries | 4 |
| Age, recorded sex and BMI | 3 |
| First-day SOFA | 1 |
| **Total** | **40** |

Identifiers and landmark time are not included in this initial predictor count. Stage 05 appends the mortality outcome.

The expanded Stage 05b and encoded Stage 05h schemas have the following expected dimensions, calculated from the source-defined panel and dictionaries (not measured from a completed run):

| Column group | Stage 05b | Stage 05h |
| --- | ---: | ---: |
| Clinical concept summaries (49 × 4) | 196 | 196 |
| Derived biomarker summaries (4 × 4) | 16 | 16 |
| Age, BMI, SOFA | 3 | 3 |
| Gender and race | 2 | 8 |
| **Candidate predictor columns** | **217** | **223** |
| Patient, ICU stay, hospital stay identifiers and landmark | 4 | 4 |
| Total ICU LOS and in-hospital mortality | 2 | 2 |
| **Total columns** | **223** | **229** |

The final encoded files are located at `data/05b_clinical_mortality_windows/{mimic,eicu}/mortality_windows_encoded.csv.gz`. They have identical ordered schemas, not necessarily identical measurement coverage or patient counts. The encoded feature order includes columns that must be excluded from mortality prediction, especially total ICU LOS, identifiers and the target itself. Landmark time may be used separately according to the modeling design. No model fitting or clinical missing-value imputation is performed here.

## Reproducibility and data governance

The pipeline records SHA-256 digests, stage manifests, cohort counts, unit decisions and feature availability. Downstream scripts validate upstream lineage and patient/stay linkage, and several check row counts and unique landmark keys. Temporary output directories are used before publishing completed stage outputs. Missing values are retained rather than silently replaced with normal scores.

Keep raw databases, patient-level derived datasets, cohort audits and local review files outside the public repository. Publish code, non-sensitive configuration and documentation only, in accordance with the relevant data-use agreements. Do not commit database credentials or restricted clinical data. Large generated archives should also remain outside Git. A successful Git push does not establish permission to distribute clinical data.
