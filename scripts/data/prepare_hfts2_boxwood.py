"""Match Boxwood final quality-filtered events to the same well's disclosed water job."""
import re
import pandas as pd
from prepare_water_regions import DATA, write_json
from src.data.preprocessing import estimate_mc_max_curvature

BASE = DATA / "HFTS2_Boxwood"
RAW = BASE / "raw"
OUT = BASE / "processed"


def prepare():
    jobs=pd.read_csv(RAW/"boxwood_fracfocus.csv",dtype={"APINumber":str})
    assert len(jobs)==3 and jobs.APINumber.is_unique and jobs.TotalBaseWaterVolume.gt(0).all()
    events=[]
    for f in sorted(RAW.glob("*Filtered*.csv")):
        well=re.search(r"Events_(\dH)_",f.name)[1]
        job=jobs.loc[jobs.WellName.str.endswith(" "+well)].iloc[0]
        start=pd.Timestamp(job.JobStartDate)
        end=pd.Timestamp(job.JobEndDate)
        # FracFocus does not specify a time zone here. Keep the interval shared by both clocks.
        left=max(start.tz_localize("America/Chicago").tz_convert("UTC"),start.tz_localize("UTC"))
        right=min(end.tz_localize("America/Chicago").tz_convert("UTC"),end.tz_localize("UTC"))
        cols=["File Name","Origin Time - Date (UTC)","Origin Time - Time (UTC)","Origin Time - Millisecond (UTC)",
              "Brune Magnitude","Stage","Easting","Northing","Depth TVDSS","Misfit","Slurry","Wellhead","Inline","Btm"]
        x=pd.read_csv(f,skiprows=[1],usecols=cols)
        x["time_iso"]=pd.to_datetime(x["Origin Time - Date (UTC)"]+" "+x["Origin Time - Time (UTC)"],format="%m/%d/%Y %H:%M:%S",utc=True)+pd.to_timedelta(x["Origin Time - Millisecond (UTC)"],unit="ms")
        x=x.loc[x.time_iso.ge(left)&x.time_iso.lt(right)].copy()
        x["well_id"]=job.APINumber
        x=x.rename(columns={"File Name":"event_id","Brune Magnitude":"magnitude","Slurry":"slurry_bbl_min","Wellhead":"wellhead_psi","Easting":"easting_ft","Northing":"northing_ft","Depth TVDSS":"depth_tvdss_ft","Inline":"inline_ppg","Btm":"bottom_ppg"})
        events.append(x)
    eq=pd.concat(events).sort_values("time_iso").dropna(subset=["magnitude"])
    ties=eq.event_id.duplicated(keep=False)|eq.time_iso.duplicated(keep=False)
    eq=eq.loc[~ties].reset_index(drop=True)
    a,b=[int(len(eq)*q) for q in (.7,.85)]
    mc=round(float(estimate_mc_max_curvature(eq.magnitude.iloc[:a],bin_width=.1,plot=False)[0]),2)
    eq["split"]="test"
    eq.loc[:b-1,"split"]="validation"
    eq.loc[:a-1,"split"]="train"
    eq["above_train_mc"]=eq.magnitude.gt(mc)
    counts=eq.loc[eq.above_train_mc].groupby("split").size().to_dict()
    assert counts["train"]>1500
    jobs["time_iso"]=pd.to_datetime(jobs.JobEndDate,format="%m/%d/%Y %I:%M:%S %p").dt.tz_localize("America/Chicago").dt.tz_convert("UTC")
    jobs["volume_m3"]=jobs.TotalBaseWaterVolume*.003785411784
    OUT.mkdir(exist_ok=True)
    eq.to_csv(OUT/"HFTS2_Boxwood_eq_processed.csv",index=False)
    jobs.sort_values("time_iso").to_csv(OUT/"HFTS2_Boxwood_inj_processed.csv",index=False)
    summary=dict(paired=len(eq),train_mc=mc,counts=counts,wells=len(jobs),water_volume_records=len(jobs),
                 events_with_slurry_reading=int(eq.slurry_bbl_min.notna().sum()),tied_or_duplicate_rows_excluded=int(ties.sum()),
                 scope="Final multiwell misfit-filtered catalog. Independent base-water volumes are available at job resolution only. Slurry and pressure channels are sampled at detected events; they must not be used to predict that same event or treated as continuous telemetry.")
    write_json(OUT/"HFTS2_Boxwood_summary.json",summary)
    print(summary)


if __name__=="__main__":
    prepare()
