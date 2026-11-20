"""Pair Raton Basin earthquakes with historical monthly rates, separated across the state line."""
import csv

import pandas as pd

from prepare_water_regions import BARREL_M3, DATA, save_region, write_json

INPUT = DATA / "Raton_Inputs" / "raw"
COLORADO = {
    "Apache Canyon 19-10", "VPR C 14", "Jarosa", "Polly", "Hill Ranch Deep", "Southpaw",
    "Beardon", "Cottontail Pass", "Wild Boar", "VPR C 39", "Long Canyon", "La Garita",
    "Cimarron", "Weston", "Del Agua", "Ferminia", "Lopez Canyon", "VPR C 204", "PCW",
    "Apache Canyon 10-3", "Sawtooth",
}
NEW_MEXICO = {"VPR A 007", "VPR A 042", "VPR A 182", "VPR A 500", "VPR B 027", "VPR D 025", "VPR E 099"}


def prepare():
    records = []
    for block in (INPUT / "catalog_all_up_mag.pf").read_text().split("--------------------------------------------"):
        if block.strip():
            records.append(dict(line.split(" = ", 1) for line in block.strip().splitlines()))
    eq = pd.DataFrame(records)
    assert len(eq) == 95993
    eq["event_id"] = "raton15751302:" + (eq.index + 1).astype(str)
    eq["time_iso"] = pd.to_datetime(eq.time, utc=True)
    for field in ["latitude", "longitude", "magnitude", "depth"]:
        eq[field] = pd.to_numeric(eq[field], errors="raise")
    eq["depth_km"] = eq.depth / 1000
    eq["magnitude_type"] = "ML"
    path = INPUT / "Raton_UpdatedInjection_BAU.csv"
    with path.open() as f:
        header = [s.strip() for s in next(csv.reader(f))[8:]]
    assert len(set(header)) == 29 and COLORADO.isdisjoint(NEW_MEXICO)
    assert set(header) - COLORADO - NEW_MEXICO == {"San Pablo 11-4"}
    rates = pd.read_csv(path, skiprows=1)
    rates["source_date"] = pd.to_datetime(rates.Date, format="%m/%d/%Y")
    rates = rates[rates.source_date.between("2016-08-01", "2022-05-01")].copy()
    assert len(rates) == 70 and rates.source_date.is_unique
    assert rates.MonthDays.eq(rates.source_date.dt.days_in_month).all()
    for i, well in enumerate(header, 1):
        rates[well] = rates[f"Q{i}"] * rates.MonthDays / BARREL_M3
    cols = ["event_id", "time_iso", "magnitude", "magnitude_type", "latitude", "longitude", "depth_km"]
    for name, wells, area in [
        ("Raton_LasAnimas", COLORADO, eq.latitude.ge(37.02)),
        ("Raton_Colfax", NEW_MEXICO, eq.latitude.le(36.98)),
    ]:
        long = rates.melt(id_vars=["source_date"], value_vars=sorted(wells), var_name="well_id", value_name="volume_bbl")
        save_region(name, eq.loc[area, cols], long, "M", min_training_events=1501, timezone="America/Denver")
        write_json(DATA / name / "sources.json", dict(dataset=name, shared_manifest="../Raton_Inputs/sources.json",
                   wells=sorted(wells), selection="Raton study catalog latitude >=37.02 for Las Animas or <=36.98 for Colfax. Intervening strip omitted. Retrospective well rates in m3/day through May 2022. San Pablo 11-4 omitted pending independent geographic match. These two regional series share one sedimentary basin."))


if __name__ == "__main__":
    prepare()
