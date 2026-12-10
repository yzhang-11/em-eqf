"""Build the HFTS-1 Sugg A-171 first-stimulation catalog and water-phase tracer volume series."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from prepare_water_regions import DATA, write_json
from src.data.preprocessing import estimate_mc_max_curvature

BASE = DATA / "HFTS1_Sugg"
RAW = BASE / "raw"
OUT = BASE / "processed"


def water_segments():
    rows = []
    for path in sorted(RAW.glob("*.xlsm")):
        book = pd.ExcelFile(path, engine="calamine")
        table = book.parse("CFT Data Table", header=None)
        table = table.set_index(table.columns[table.eq("Traced Segment").any()][0])
        well = "SUGG-A-171 " + re.search(r"#(\w+) Rd", path.name)[1]
        for column, value in table.loc["Traced Segment"].dropna().items():
            first, last = sorted(map(int, str(value).split("-")))
            date = pd.Timestamp(table.loc["Stim Date", column])
            gallons = float(table.loc["Traced Fluid (gal)", column])
            assert gallons > 0
            rows.append(dict(well_id=well, first_stage=first, last_stage=last,
                             stim_date=date, volume_us_gal=gallons, volume_m3=gallons*0.003785411784))
    return pd.DataFrame(rows)


def prepare():
    water = water_segments()
    stages = water.assign(stage=[range(a, b+1) for a,b in zip(water.first_stage,water.last_stage)]).explode("stage")
    assert not stages.duplicated(["well_id","stage"]).any()
    eq = pd.read_csv(RAW / "sugg-a-171-pads-events.csv", dtype={"Event Number": str}, low_memory=False)
    eq = eq.loc[eq.Solution.eq("Final")].copy()
    eq["stage"] = pd.to_numeric(eq.Stage.str.extract(r" - Stage (\d+)$")[0])
    eq["well_id"] = eq["Treatment Well"]
    eq = eq.merge(stages[["well_id","stage","stim_date"]], on=["well_id","stage"], validate="many_to_one")
    eq["time_iso"] = pd.to_datetime(eq["Origin Date (Local)"]+" "+eq["Origin Time (Local)"]+eq["Time Zone Offset"],
                                     format="%m-%d-%Y %H:%M:%S%z",utc=True) + pd.to_timedelta(eq["Origin Time (partial seconds)"],unit="s")
    eq["magnitude"] = pd.to_numeric(eq.Magnitude)
    assert eq.EPSG.eq("EPSG:2277").all()
    eq["longitude"],eq["latitude"] = Transformer.from_crs(2277,4326,always_xy=True).transform(eq["Easting ft (Abs)"],eq["Northing ft (Abs)"])
    eq["depth_tvd_ft"] = eq["Depth ft (TVD)"]
    eq["event_id"] = "hfts1:" + eq["Event Number"]
    assert eq.event_id.is_unique
    eq = eq.loc[np.isfinite(eq.magnitude) & eq.time_iso.notna() & ~eq.time_iso.duplicated(keep=False)].sort_values("time_iso").copy()
    # The published group dates are day-resolution. Verify dates against the assigned events.
    clock = eq.time_iso.dt.tz_convert("America/Chicago").dt.tz_localize(None).dt.normalize()
    lag = (clock-eq.stim_date).dt.days
    print("event dates minus reported stimulation date (days)", lag.min(), lag.max())
    # Use one fixed reporting lag. Some final-stage events cross local midnight.
    assert lag.max() <= 1
    water["time_iso"] = (water.stim_date + pd.Timedelta(days=2)).dt.tz_localize("America/Chicago").dt.tz_convert("UTC")
    a,b = [int(len(eq)*q) for q in (.7,.85)]
    mc = round(float(estimate_mc_max_curvature(eq.magnitude.iloc[:a], bin_width=.1, plot=False)[0]),2)
    eq["split"] = np.repeat(["train","validation","test"],[a,b-a,len(eq)-b])
    eq["above_train_mc"] = eq.magnitude.gt(mc)
    counts = eq.loc[eq.above_train_mc].groupby("split").size().to_dict()
    assert counts["train"]>1500
    OUT.mkdir(exist_ok=True)
    cols=["event_id","time_iso","well_id","stage","magnitude","latitude","longitude","depth_tvd_ft","split","above_train_mc"]
    eq[cols].to_csv(OUT/"HFTS1_Sugg_eq_processed.csv",index=False)
    water.sort_values(["time_iso","well_id"]).to_csv(OUT/"HFTS1_Sugg_inj_processed.csv",index=False)
    summary=dict(paired=len(eq),train_mc=mc,counts=counts,wells=water.well_id.nunique(),volume_records=len(water),
                 units="US gallons; cubic metres per traced stage group",clock="Earthquake local origin plus source UTC offset and fractional seconds. Group-level hydraulic volumes have day-resolution dates.",
                 scope="First stimulation, Final solutions only. Campaign observed during selected stages; inter-stage gaps have unknown monitoring exposure.")
    write_json(OUT/"HFTS1_Sugg_summary.json",summary)
    print(summary)


if __name__=="__main__":
    prepare()
