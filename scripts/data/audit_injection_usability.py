"""Audit historical injection inputs and build retrospective next-event covariates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "experiments/revision/injection_usability"
NATIVE = {
    "Bedretto_VALTER": ("time_iso", "hydraulic_record", "inj_rate_m3_min"),
    "Grimsel_ISC": ("time_native_ms", "experiment", "flow_m3_min"),
    "Paralana": ("time_native_ms", "experiment", "flow_m3_min"),
    "MSEEL_MIP3H": ("time_native", "stage", "flow_m3_min"),
}
SPARSE = {"HFTS1_Sugg","HFTS2_Boxwood","Ohio_Harrison"}


def seconds(values, clock):
    if clock == "time_native_ms":
        return values.astype(float) / 1000
    return pd.to_datetime(values, format="mixed", utc=True).astype("datetime64[ns, UTC]").astype("int64") / 1e9


def scored(x, summary, clock):
    x=x.copy()
    x["ts"]=seconds(x[clock], clock)
    if "split" not in x:
        boundaries=seconds(pd.Series([summary["val_start_ts"],summary["test_start_ts"]]),"time_iso")
        x["split"]=np.select([x.ts.lt(boundaries.iloc[0]),x.ts.lt(boundaries.iloc[1])],["train","validation"],default="test")
    if "above_train_mc" in x:
        keep=x.above_train_mc
    else:
        keep=x.magnitude.gt(summary["mc"])
    return x.loc[keep].sort_values("ts").copy()


def core(n, x, window, clock, group=None):
    x=x.copy()
    x["window"]=window
    x=x[x.window.notna()].copy()
    # Drop every tied target, and break the sequence there so intervals never bridge a tie.
    ties=x.duplicated(["window","ts"],keep=False)
    x["segment"]=ties.groupby(x.window).cumsum()
    x=x[~ties].copy()
    x["origin"]=x.groupby(["window","segment"]).ts.shift()
    x=x.dropna(subset=["origin"]).copy()
    x["dataset"]=n
    x["clock"]=clock
    return x


def summarize(x, row):
    for k in ["train","validation","test"]:
        g=x[x.split.eq(k)]
        row["usable_"+k]=len(g)
        row["used_water_times_"+k]=g.water_time.nunique()


def fixed_well_rates(folder, dataset, summary, reports, aligned, row):
    by_well=pd.read_csv(folder/f"{dataset}_inj_by_well.csv", dtype={"well_id":str})
    table=by_well.pivot(index="source_date",columns="well_id",values="volume_bbl")
    dates=pd.DatetimeIndex(pd.to_datetime(table.index))
    ends=(dates+pd.offsets.MonthBegin(1)).tz_localize("America/Chicago")
    starts=dates.tz_localize("America/Chicago")
    training=ends < pd.Timestamp(summary["val_start_ts"])
    cohort=table.columns[table.loc[training].notna().all() & table.loc[training].gt(0).any()]
    row["fixed_training_wells"]=len(cohort)
    if not len(cohort):
        return
    volume=table[cohort].sum(axis=1,min_count=len(cohort))
    rates=volume.to_numpy()*.158987294928/((ends-starts).total_seconds()/60)
    lookup=pd.Series(rates,index=seconds(pd.Series(ends),"time_iso"))
    aligned["fixed_well_rate_m3_min"]=aligned.water_time.map(lookup)
    for split in ["train","validation","test"]:
        row["fixed_usable_"+split]=int(aligned.loc[aligned.split.eq(split),"fixed_well_rate_m3_min"].notna().sum())
    pd.Series(cohort,name="well_id").to_csv(OUT/f"{dataset}_training_wells.csv",index=False)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    features=[]; audit=[]
    for p in sorted(DATA.glob("*/processed")):
        n=p.parent.name
        injpaths=list(p.glob("*inj*processed.csv"))
        if not injpaths:continue
        row=dict(dataset=n,use="legacy_review",reason="native coverage, time convention and train-only cutoff require a separate check")
        audit.append(row)
        ep=p/f"{n}_eq_processed.csv";ip=p/f"{n}_inj_processed.csv";sp=p/f"{n}_summary.json"
        if not (sp.exists() and ip.exists() and ep.exists()):continue
        s=json.loads(sp.read_text())
        h=pd.read_csv(ip)
        if n=="Rotokawa" or n=="Clearfield":
            row.update(use="hold",reason="hourly injection timezone unresolved" if n=="Rotokawa" else "slurry rate, no separate clean-water channel")
            continue
        if n not in NATIVE and n not in SPARSE and "period_end_exclusive" not in h and n!="Musreau_Lake":continue
        clock,group,rate=NATIVE.get(n,("time_iso",None,None))
        x=scored(pd.read_csv(ep,dtype={"event_id":str}),s,clock)
        row["scored_train"]=int(x.split.eq("train").sum())
        if n in SPARSE:
            h["ts"]=seconds(h.time_iso,"time_iso")
            row.update(use="coarse_only",reason="volume per job or stage group; unknown public filing lag",independent_records=len(h),distinct_water_times=h.ts.nunique())
            # Site-level counts are optimistic: even past jobs from other wells are allowed.
            origin=x.ts.shift()
            idx=np.searchsorted(np.sort(h.ts.unique()),origin,side="left")-1
            for k in ["train","validation","test"]:
                m=x.split.eq(k)&origin.notna()&(idx>=0)
                row["site_prior_"+k]=int(m.sum())
                row["used_water_times_"+k]=len(np.unique(idx[m]))
            continue
        if n in NATIVE:
            w=pd.read_csv(p/f"{n}_observation_windows.csv").rename(columns={"group":group})
            lo,hi=("start_native_ms","end_native_ms") if clock=="time_native_ms" else ("start","end")
            w["lo"]=seconds(w[lo],clock);w["hi"]=seconds(w[hi],clock)
            h["ts"]=seconds(h[clock],clock)
            parts=[]
            for key,events in x.groupby(group):
                windows=w[w[group].eq(key)].sort_values("lo")
                pump=h[h[group].eq(key)&np.isfinite(h[rate])].sort_values("ts")
                assert not pump.ts.duplicated().any()
                if windows.empty or pump.empty:continue
                pos=windows.lo.searchsorted(events.ts,side="right")-1
                near=windows.iloc[np.maximum(pos,0)]
                valid=(pos>=0)&(events.ts.to_numpy()<=near.hi.to_numpy())
                a=core(n,events.loc[valid],near.index.to_numpy()[valid],clock)
                i=pump.ts.searchsorted(a.origin,side="left")-1
                pp=pump.iloc[np.maximum(i,0)]
                ok=(i>=0)&(pp.ts.to_numpy()>=a.window.map(w.lo).to_numpy())
                a=a.loc[ok].copy()
                a["water_time"]=pp.ts.to_numpy()[ok];a["rate_m3_min"]=pp[rate].to_numpy()[ok]
                parts.append(a)
            a=pd.concat(parts)
            row.update(use="measured_windows",reason="strictly earlier pump reading in same continuous observation window")
        else:
            daily=n=="Musreau_Lake" or s.get("pump_resolution")=="calendar day"
            res="D" if daily else "M"
            h["ts"]=seconds(h.time_iso,"time_iso")
            h=h.sort_values("ts")
            if n=="Musreau_Lake":
                h["date"]=pd.to_datetime(h.time_iso,utc=True).dt.tz_localize(None).dt.to_period("D")-1
                rate="mean_flow_m3_min"
            else:
                h["date"]=pd.to_datetime(h.source_date).dt.to_period(res)
                row["conflicting_well_periods"]=s.get("conflicting_well_periods")
                row["min_valid_fraction_of_listed"]=float((h.reporting_wells/h.listed_wells).min())
                rate="inj_rate_m3_min"
            row["independent_records"]=len(h)
            h=h[np.isfinite(h[rate])].copy()
            assert h.ts.is_unique and h.date.is_unique
            h["window"]=h.date.astype("int64").diff().ne(1).cumsum()
            # A total applies to the immediately following reporting period only.
            if n=="Musreau_Lake":
                epoch=pd.to_datetime(h.ts,unit="s",utc=True)
                assert epoch.dt.hour.nunique()==1 and epoch.dt.minute.eq(0).all()
                key=(pd.to_datetime(x.ts,unit="s",utc=True)-pd.Timedelta(hours=int(epoch.dt.hour.iloc[0]))).dt.tz_localize(None).dt.to_period("D")
            else:
                key=pd.to_datetime(x.injection_period).dt.to_period(res)
            a=core(n,x,key.map(h.set_index("date").window),clock)
            i=h.ts.searchsorted(a.origin,side="left")-1
            pp=h.iloc[np.maximum(i,0)]
            # Require coverage throughout the interval and at most one period of lag at origin.
            if n=="Musreau_Lake":
                origkey=(pd.to_datetime(a.origin,unit="s",utc=True)-pd.Timedelta(hours=int(epoch.dt.hour.iloc[0]))).dt.tz_localize(None).dt.to_period("D")
            else:
                zone="America/Denver" if n.startswith("Raton_") else "America/Chicago"
                origkey=pd.to_datetime(a.origin,unit="s",utc=True).dt.tz_convert(zone).dt.tz_localize(None).dt.to_period(res)
            ok=(i>=0)&((pp.date+1).to_numpy()==origkey.to_numpy())&(pp.window.to_numpy()==a.window.to_numpy())
            a=a.loc[ok].copy()
            a["water_time"]=pp.ts.to_numpy()[ok];a["rate_m3_min"]=pp[rate].to_numpy()[ok]
            if "listed_wells" in pp:
                a["listed_wells"]=pp.listed_wells.to_numpy()[ok];a["reporting_wells"]=pp.reporting_wells.to_numpy()[ok]
            row.update(use="reported_daily" if daily else "reported_monthly",reason="previous completed reporting period; historical reconstruction, filing latency unknown")
        assert (a.water_time<a.origin).all() and (a.origin<a.ts).all()
        if n in {"Oklahoma_EastCentral","Oklahoma_WestCentral"}:
            fixed_well_rates(p,n,s,h,a,row)
        summarize(a,row)
        features.append(a.reindex(columns=["dataset","window","clock","event_id","split","origin","ts","water_time","rate_m3_min","fixed_well_rate_m3_min","reporting_wells","listed_wells"]))
    pd.concat(features,ignore_index=True).to_parquet(OUT/"interval_water.parquet",index=False)
    summary=pd.DataFrame(audit)
    # Complete reports among the wells listed for that period. The reporting cohort may vary.
    ready=pd.concat(features,ignore_index=True)
    ready=ready[ready.listed_wells.isna() | ready.listed_wells.eq(ready.reporting_wells)]
    counts=ready.groupby(["dataset","split"]).size().unstack(fill_value=0)
    selected=counts.index[(counts.train>1500)&(counts.validation>0)&(counts.test>0)]
    counts.loc[selected,["train","validation","test"]].join(summary.set_index("dataset")["use"]).to_csv(OUT/"selected_datasets.csv")
    ready[ready.dataset.isin(selected)].to_parquet(OUT/"selected_intervals.parquet",index=False)
    summary.to_csv(OUT/"usability.csv",index=False)


if __name__=="__main__":
    run()
