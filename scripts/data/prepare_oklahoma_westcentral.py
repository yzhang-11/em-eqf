"""Pair 2015-2023 OGS reviewed/archived earthquakes with reported saltwater disposal."""
import json
import pandas as pd
from prepare_oklahoma_templates import GROUPS, match_previous_events, metered_disposal
from prepare_water_regions import DATA, OK_COUNTIES, RAW, areas_for, save_region, write_json

NAME = "Oklahoma_WestCentral"
COUNTIES = ["Kingfisher", "Blaine", "Canadian", "Grady", "Caddo", "McClain", "Dewey",
            "Custer", "Washita", "Beckham", "Roger Mills"]


def prepare():
    bounds=json.loads((RAW/"ok_boundaries.json").read_text())
    reports=metered_disposal(range(2015,2024),COUNTIES,bounds)
    for path in DATA.glob("Oklahoma_*/processed/*_inj_by_well.csv"):
        if path.parents[1].name != NAME:
            assert set(reports.well_id).isdisjoint(pd.read_csv(path,usecols=["well_id"],dtype=str).well_id)
    # Remove conflicting reports before testing county-month coverage.
    volumes=reports.assign(volume_bbl=pd.to_numeric(reports.volume_bbl,errors="coerce"))
    valid=volumes[volumes.volume_bbl.ge(0)].groupby(["area","source_date","well_id"]).volume_bbl.nunique()
    covered=valid[valid.eq(1)].reset_index()[["area","source_date"]].drop_duplicates()
    events=[]
    for year in range(2015,2024):
        f=RAW/f"OGS_archive{year}.csv"
        x=pd.read_csv(f,low_memory=False)
        x["event_id"]="ogs:"+str(year)+":row:"+(x.index+2).astype(str)
        x["magnitude"]=x["prefmag" if "prefmag" in x else "magnitude"]
        if "status" in x and "prefmag" not in x:
            x=x[(x.status.eq("Reviewed") | x.status.isna())].copy()
        x["time_iso"]=pd.to_datetime(x.origintime,format="mixed",utc=True)
        x["area"]=areas_for(x.longitude,x.latitude,bounds,COUNTIES)
        x["source_date"]=x.time_iso.dt.tz_convert("America/Chicago").dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
        x=x.merge(covered,on=["area","source_date"],validate="many_to_one")
        x["depth_km"]=x["depth" if "depth" in x else "depth_km"]
        events.append(x[["event_id","area","time_iso","magnitude","latitude","longitude","depth_km"]])
    paired = pd.concat(events, ignore_index=True)
    duplicate = match_previous_events(paired, counties=[*OK_COUNTIES, *GROUPS])
    save_region(NAME, paired.drop(index=list(duplicate)), reports, "M", min_training_events=1501)
    write_json(DATA/NAME/"sources.json",dict(dataset=NAME,counties=COUNTIES,
        earthquake_manifest="../US_Disposal_Inputs/sources.json",water_manifest="../Oklahoma_Template_Inputs/sources.json",
        note="OGS archive catalog, 2015-2023, available reviewed/status-unspecified historical entries. Keep events only in counties with at least one unambiguous metered saltwater disposal well report that month. Includes background and potentially HF-related events."))


if __name__=="__main__":
    prepare()
