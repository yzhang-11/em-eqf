"""Pair Harrison County pad catalogs with the union of each pad's disclosed water jobs."""
import pandas as pd
from prepare_water_regions import DATA, write_json
from src.data.preprocessing import estimate_mc_max_curvature

BASE = DATA / "Ohio_Harrison"
RAW = BASE / "raw"
OUT = BASE / "processed"


def prepare():
    reports = pd.read_csv(RAW / "harrison_fracfocus.csv", dtype={"APINumber": str})
    reports = reports.loc[~reports.is_duplicate & reports.TotalBaseWaterVolume.gt(0)].copy()
    reports["start"] = pd.to_datetime(reports.JobStartDate,format="%m/%d/%Y %I:%M:%S %p").dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    reports["time_iso"] = (pd.to_datetime(reports.JobEndDate,format="%m/%d/%Y %I:%M:%S %p")+pd.Timedelta(days=1)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    assert reports.DisclosureId.is_unique and reports.time_iso.gt(reports.start).all()
    eq, jobs, windows = [], [], []
    for pad in ["Hamilton", "Ryser"]:
        x = pd.read_csv(RAW / f"{pad}OH.txt", sep=r"\s+", dtype={"epoch":str})
        x["event_id"] = pad + ":" + (x.index+2).astype(str)
        seconds = x.epoch.str.split(".",expand=True)
        x["time_iso"] = pd.to_datetime(seconds[0].astype(int),unit="s",utc=True)+pd.to_timedelta(seconds[1].str.pad(9,side="right",fillchar="0").astype(int),unit="ns")
        x["pad"] = pad
        selected = reports.loc[reports.WellName.str.contains(pad,case=False)].copy()
        selected = selected.loc[selected.time_iso.gt(x.time_iso.min()) & selected.start.le(x.time_iso.max())]
        selected["pad"] = pad
        jobs.append(selected)
        merged=[]
        for r in selected.sort_values("start").itertuples():
            if merged and r.start<=merged[-1][1]:
                merged[-1][1]=max(merged[-1][1],r.time_iso)
            else:
                merged.append([r.start,r.time_iso])
        for start,end in merged:
            mask = x.time_iso.ge(start) & x.time_iso.lt(end)
            eq.append(x.loc[mask])
            windows.append(dict(pad=pad,start=start,end_exclusive=end))
    eq=pd.concat(eq).rename(columns={"mag":"magnitude"}).sort_values("time_iso").dropna(subset=["magnitude"])
    eq=eq.loc[~eq.time_iso.duplicated(keep=False)].reset_index(drop=True)
    assert eq.event_id.is_unique
    a,b=[int(len(eq)*q) for q in (.7,.85)]
    mc=round(float(estimate_mc_max_curvature(eq.magnitude.iloc[:a],bin_width=.1,plot=False)[0]),2)
    eq["split"]="test"
    eq.loc[:b-1,"split"]="validation"
    eq.loc[:a-1,"split"]="train"
    eq["above_train_mc"]=eq.magnitude.gt(mc)
    counts=eq.loc[eq.above_train_mc].groupby("split").size().to_dict()
    assert counts["train"]>1500
    jobs=pd.concat(jobs).sort_values("time_iso")
    jobs["volume_m3"]=jobs.TotalBaseWaterVolume*.003785411784
    OUT.mkdir(exist_ok=True)
    jobs.to_csv(OUT/"Ohio_Harrison_inj_processed.csv",index=False)
    eq.to_csv(OUT/"Ohio_Harrison_eq_processed.csv",index=False)
    pd.DataFrame(windows).to_csv(OUT/"Ohio_Harrison_observation_windows.csv",index=False)
    summary=dict(paired=len(eq),train_mc=mc,counts=counts,wells=jobs.APINumber.nunique(),job_records=len(jobs),
                 note="Base-water volume per disclosed job. Job end is day-resolution. Retrospective total; public filing can lag completion. Preserve pad windows; do not assign per-event well locations or infer stage rates.")
    write_json(OUT/"Ohio_Harrison_summary.json",summary)
    print(summary)


if __name__=="__main__":
    prepare()
