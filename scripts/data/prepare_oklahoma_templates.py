"""Pair Skoumal et al. template detections with metered OCC saltwater disposal filings."""
import calendar
import json

import numpy as np
import pandas as pd

from prepare_water_regions import DATA, OK_COUNTIES, RAW, areas_for, save_region, write_json

SINGLE_COUNTIES = ("Lincoln", "Oklahoma", "Woodward")
GROUPS = {
    **{county: [county] for county in SINGLE_COUNTIES},
    "EastCentral": ["Seminole", "Pottawatomie", "Okfuskee"],

}
COUNTIES = [county for counties in GROUPS.values() for county in counties]
assert len(COUNTIES) == len(set(COUNTIES))
INPUT = DATA / "Oklahoma_Template_Inputs" / "raw"


def match_previous_events(events, counties=OK_COUNTIES):
    """Flag detections near old OGS origins across a county boundary (2 s and 5 km)."""
    old = []
    for county in counties:
        name = "Oklahoma_" + county
        old.append(pd.read_csv(DATA / name / "processed" / f"{name}_eq_processed.csv",
                               usecols=["time_iso", "latitude", "longitude"]))
    old = pd.concat(old, ignore_index=True)
    old["time_iso"] = pd.to_datetime(old.time_iso, utc=True, format="mixed")
    old = old.sort_values("time_iso")
    times = old.time_iso.to_numpy("datetime64[ms]").astype("int64")
    candidates = events.time_iso.to_numpy("datetime64[ms]").astype("int64")
    left = times.searchsorted(candidates - 2000)
    right = times.searchsorted(candidates + 2000, side="right")
    matched = set()
    for i in np.flatnonzero(right > left):
        nearby = old.iloc[left[i]:right[i]]
        lat, lon = events.iloc[i][["latitude", "longitude"]]
        distance = np.hypot((nearby.latitude-lat)*111.2, (nearby.longitude-lon)*111.2*np.cos(np.deg2rad(lat)))
        if distance.le(5).any():
            matched.add(events.index[i])
    return matched

def metered_disposal(years, counties, bounds):
    reports = []
    for year in years:
        y = pd.read_excel(INPUT / f"uic{year}.xlsx", engine="calamine", dtype={"API": str})
        y = y.loc[y.County.str.title().isin(counties) & y.MeasurementType.eq("METERED") &
                  y.FluidType.str.strip().str.upper().eq("SALTWATER") & y.WellType.isin(["2DNC", "2DCm", "2D", "SWD"])].copy()
        y["area"] = areas_for(y.LON, y.LAT, bounds, counties)
        y = y[y.area.eq(y.County.str.title())]
        assert y.ReportYear.dt.year.eq(year).all()
        months = {f"{calendar.month_abbr[m]} Vol": m for m in range(1, 13)}
        long = y.melt(id_vars=["API", "area"], value_vars=list(months), var_name="month", value_name="volume_bbl")
        long["source_date"] = pd.to_datetime(dict(year=year, month=long.month.map(months), day=1))
        reports.append(long.rename(columns={"API": "well_id"}))
    reports = pd.concat(reports)
    assert not reports.groupby("well_id").area.nunique().gt(1).any()
    return reports


def prepare():
    bounds = json.loads((RAW / "ok_boundaries.json").read_text())
    x = pd.read_csv(INPUT / "ok_template.csv")
    x["event_id"] = "skoumal2020:row:" + (x.index + 2).astype(str)
    x = x[x.year.between(2011, 2016)].copy()
    x["time_iso"] = pd.to_datetime(x[["year", "month", "day", "hour", "minute"]], utc=True) + pd.to_timedelta(x.second, unit="s")
    x = x.rename(columns={"mag": "magnitude", "depth": "depth_km", "long": "longitude", "lat": "latitude"})
    x["area"] = areas_for(x.longitude, x.latitude, bounds, COUNTIES)
    x = x.loc[x.area.notna()].copy()
    duplicate = match_previous_events(x)
    print(f"Excluded {len(duplicate)} nearby origins from previous regions")
    x = x.drop(index=list(duplicate))
    reports = metered_disposal(range(2011, 2017), COUNTIES, bounds)
    previous = set()
    for path in DATA.glob("Oklahoma_*/processed/*_inj_by_well.csv"):
        if path.parents[1].name not in {"Oklahoma_" + k for k in GROUPS}:
            previous.update(pd.read_csv(path, usecols=["well_id"], dtype=str).well_id)
    if previous.intersection(reports.well_id):
        raise ValueError("A disposal well already occurs in an earlier regional dataset")
    columns = ["event_id", "time_iso", "latitude", "longitude", "depth_km", "magnitude"]
    for region, counties in GROUPS.items():
        name = "Oklahoma_" + region
        events = x.loc[x.area.isin(counties)].copy()
        selected = reports.loc[reports.area.isin(counties)]
        if len(counties) > 1:
            # Only pair an earthquake when at least one local well reported in that county-month.
            usable = selected.loc[pd.to_numeric(selected.volume_bbl, errors="coerce").ge(0), ["area", "source_date"]].drop_duplicates()
            events["source_date"] = events.time_iso.dt.tz_convert("America/Chicago").dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
            events = events.merge(usable, on=["area", "source_date"], validate="many_to_one")
        save_region(name, events[columns], selected, "M", min_training_events=1501)
        write_json(DATA / name / "sources.json", dict(dataset=name, shared_manifest="../Oklahoma_Template_Inputs/sources.json",
                   region=(region + " County, Oklahoma" if len(counties) == 1 else ", ".join(counties) + ", Oklahoma"), selection="Epicenter and metered saltwater disposal wells inside county polygon. Template-based coordinates can repeat. Regional association does not establish individual-event causation. Monthly totals cover only the selected reporting wells."))


if __name__ == "__main__":
    prepare()
