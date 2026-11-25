"""Audit BMI inputs for the existing P6 Stage 04c run. Never rewrites its outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

CSV = dict(dtype="string", keep_default_na=False)
ITEMS = {"226730": ("height", 0, ["cm"], .01), "226707": ("height", 1, ["in","inch","inches"], .0254),
         "226512": ("weight", 0, ["kg","kgs","kilogram","kilograms"], 1.),
         "226531": ("weight", 1, ["lb","lbs","pound","pounds"], .45359237)}


def positive(values):
    x = pd.to_numeric(values, errors="coerce").astype(float)
    return x.where(np.isfinite(x) & x.gt(0) & x.ne(999999))


def mimic(data, dest, size):
    cols = ["stay_id","source_itemid","source_variable","value","unit","event_offset_minutes","available_offset_minutes"]
    parts = []
    groups = Counter()
    scanned = 0
    path = data/"02_raw_events"/"mimic"/"chartevents.csv.gz"
    for chunk in pd.read_csv(path, usecols=cols, chunksize=size, **CSV):
        scanned += len(chunk)
        ids = chunk.source_itemid.str.strip().str.replace(r"\.0+$","",regex=True)
        hit = ids.isin(ITEMS)
        # Inventory other weight/height labels separately, without using them for BMI.
        candidate = hit | chunk.source_variable.str.contains(r"height|weight", case=False, regex=True, na=False)
        cand = chunk.loc[candidate, ["source_variable","unit"]].assign(item=ids[candidate], selected_item=hit[candidate])
        groups.update(cand.groupby(["item","source_variable","unit","selected_item"]).size().to_dict())
        x = chunk.loc[hit].copy()
        x["item"] = ids[hit]
        for item,g in x.groupby("item"):
            kind,priority,units,factor = ITEMS[item]
            g = g.copy()
            g["kind"],g["priority"] = kind,priority
            g["input_value"] = positive(g.value)
            g["time"] = pd.to_numeric(g.event_offset_minutes,errors="raise")
            g["ready"] = pd.to_numeric(g.available_offset_minutes.replace("",pd.NA),errors="raise")
            g["unit_ok"] = g.unit.str.strip().str.lower().isin(units)
            g["si"] = g.input_value * factor
            parts.append(g[["stay_id","item","kind","priority","time","ready","unit_ok","input_value","si"]])
    expected=json.loads((data/"02_raw_events"/"02_raw_event_manifest.json").read_bytes())["databases"]["mimic"]["tables"]["chartevents"]["events"]
    if scanned != expected:
        raise ValueError("Stage 02 chartevents count does not match manifest")
    pd.DataFrame([(*k,v) for k,v in sorted(groups.items())],
                 columns=["item","label","unit","selected_item","events"]).to_csv(dest/"mimic_item_inventory.csv",index=False)
    names=["stay_id","item","kind","priority","time","ready","unit_ok","input_value","si"]
    x=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=names)
    ok=x.unit_ok.eq(True) & x.input_value.notna()
    known=ok & x.ready.notna()
    report=[]
    for kind in ["height","weight"]:
        k=x.kind.eq(kind)
        for label, mask in [("mapped",k),("unit_and_value_ok",k & ok),("also_known_time",k & known)]:
            report.append([kind,label,int(mask.sum()),x.loc[mask,"stay_id"].nunique()])
    pd.DataFrame(report,columns=["kind","step","events","unique_stays"]).to_csv(dest/"mimic_flow.csv",index=False)
    by=["stay_id","kind","ready","time","priority","item"]
    g=x.loc[known].groupby(by,as_index=False)[["si","input_value"]].median().sort_values(by).drop_duplicates(["stay_id","kind"])
    pieces=[]
    for kind in ["height","weight"]:
        sub=g.loc[g.kind.eq(kind)].set_index("stay_id")
        pieces.append(sub[["si","ready","item","input_value"]].add_prefix(kind+"_"))
    return pd.concat(pieces,axis=1)


def eicu(data):
    p=data/"01_cohorts"/"eicu_stroke_first_icu_stay.csv.gz"
    x=pd.read_csv(p,usecols=["patientunitstayid","admissionheight","admissionweight"],**CSV)
    x=x.rename(columns={"patientunitstayid":"stay_id"}).set_index("stay_id",verify_integrity=True)
    x["height_si"]=positive(x.admissionheight)/100
    x["weight_si"]=positive(x.admissionweight)
    x["height_ready"]=0.
    x["weight_ready"]=0.
    return x


def compare(db,data,details,dest):
    p=data/"04c_demographics_windows"/db/"lab_gcs_demo_windows.csv.gz"
    windows=pd.read_csv(p,usecols=["stay_id","landmark_hours","BMI"],**CSV)
    if windows.duplicated(["stay_id","landmark_hours"]).any():
        raise ValueError("Duplicate landmark row")
    x=windows.join(details,on="stay_id",validate="many_to_one")
    hours=pd.to_numeric(x.landmark_hours,errors="raise")
    height=x.height_si.notna() & x.height_ready.le(60*hours)
    weight=x.weight_si.notna() & x.weight_ready.le(60*hours)
    bmi=(x.weight_si / x.height_si.pow(2)).where(height & weight).astype(float)
    saved=pd.to_numeric(x.BMI.replace("",pd.NA),errors="raise").astype(float)
    if not np.allclose(bmi,saved,equal_nan=True,rtol=1e-9,atol=0):
        raise ValueError(f"{db}: reconstruction differs from saved Stage 04c BMI; verify code and run directory")
    rows=[]
    for h in range(3,49,3):
        eligible=hours.eq(h)
        rows.append([h,int(eligible.sum()),int((eligible & height).sum()),int((eligible & weight).sum()),
                     int((eligible & height & weight).sum()),int((eligible & ~height & ~weight).sum())])
    report=pd.DataFrame(rows,columns=["hour","eligible","height_n","weight_n","both_BMI_n","neither_n"])
    report.to_csv(dest/f"{db}_availability.csv",index=False)
    distinct=x.assign(BMI=saved).dropna(subset=["BMI"]).sort_values("BMI").drop_duplicates("stay_id")
    extremes=pd.concat([distinct.head(10),distinct.tail(10)]).drop_duplicates("stay_id")
    extremes.drop(columns="landmark_hours").to_csv(dest/f"{db}_extremes_local.csv",index=False)
    print(db,report[report.hour.isin([3,24,48])].to_string(index=False),sep="\n")


def raw_mimic(data, root, dest, size):
    cols=["stay_id","itemid","charttime","storetime","valuenum"]
    refs=pd.read_csv(data/"01_cohorts"/"mimic_stroke_first_icu_stay.csv.gz",usecols=["stay_id","intime"],**CSV)
    refs["intime"]=pd.to_datetime(refs.intime,format="mixed",errors="raise")
    valid=pd.read_csv(data/"02_raw_events"/"mimic"/"cohort_summary.csv.gz",usecols=["stay_id","end_minutes","interval_status"],**CSV)
    refs=refs.merge(valid.loc[valid.interval_status.eq("ok")],on="stay_id",validate="one_to_one")
    refs["end_minutes"]=pd.to_numeric(refs.end_minutes,errors="raise")
    refs=refs.set_index("stay_id")
    folder=root/"icu"
    path=next((folder/("chartevents"+s) for s in [".csv.gz",".csv",".parquet"] if (folder/("chartevents"+s)).is_file()),None)
    if path is None:
        raise FileNotFoundError(folder/"chartevents.csv.gz")
    if path.suffix==".parquet":
        from pyarrow.parquet import ParquetFile
        chunks=(b.to_pandas().astype("string") for b in ParquetFile(path).iter_batches(columns=cols,batch_size=size))
    else:
        chunks=pd.read_csv(path,usecols=cols,chunksize=size,**CSV)
    counts=Counter()
    seen={}
    for c in chunks:
        c["itemid"]=c.itemid.str.strip().str.replace(r"\.0+$","",regex=True)
        c=c.loc[c.itemid.isin(ITEMS) & c.stay_id.isin(refs.index)].join(refs,on="stay_id")
        if c.empty: continue
        obs=(pd.to_datetime(c.charttime,format="mixed",errors="coerce")-c.intime).dt.total_seconds()/60
        rec=(pd.to_datetime(c.storetime,format="mixed",errors="coerce")-c.intime).dt.total_seconds()/60
        c["timing"]=np.select([obs.isna(),obs.lt(0),obs.gt(c.end_minutes),rec.gt(c.end_minutes),rec.isna()],
                             ["unknown_charttime","pre_ICU","after_end","stored_after_end","unknown_storetime"],
                             default="inside_window")
        c["numeric"]=positive(c.valuenum).notna()
        for k,g in c.groupby(["itemid","timing","numeric"]):
            counts[k]+=len(g)
            seen.setdefault(k,set()).update(g.stay_id)
    pd.DataFrame([(*k,n,len(seen[k])) for k,n in sorted(counts.items())],
                 columns=["item","timing","positive_valuenum","events","unique_stays"]).to_csv(dest/"mimic_raw_timing.csv",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=True,type=Path)
    p.add_argument("--mimic-root",type=Path,help="Also scan original chartevents to locate upstream timing losses.")
    p.add_argument("--output",type=Path)
    p.add_argument("--chunksize",type=int,default=250000)
    a=p.parse_args()
    data=a.run_dir/"data"
    out=a.output or data/"04c_bmi_audit"
    if out.exists() or a.chunksize<1: p.error("Choose a new output directory and a positive chunksize.")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest=Path(tmp)/"audit"
        dest.mkdir()
        compare("mimic",data,mimic(data,dest,a.chunksize),dest)
        compare("eicu",data,eicu(data),dest)
        if a.mimic_root: raw_mimic(data,a.mimic_root,dest,a.chunksize)
        dest.rename(out)


if __name__=="__main__":
    main()
