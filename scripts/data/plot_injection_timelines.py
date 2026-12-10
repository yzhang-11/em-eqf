"""Plot the added induced catalogs using observed injection values and catalog event counts."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as dates
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans"],"font.size":10,"pdf.fonttype":42,"svg.fonttype":"none"})
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/revision/injection_usability"

def timestamp(frame):
    if "time_native_ms" in frame:
        return pd.to_datetime(frame.time_native_ms,unit="ms")
    key = next(c for c in ("time_iso","time_native","source_date") if c in frame)
    return pd.to_datetime(frame[key],utc=True,format="mixed").dt.tz_localize(None)

def load_files(folder, pattern):
    return pd.concat([pd.read_csv(f,low_memory=False) for f in sorted(folder.glob(pattern))],ignore_index=True)

def panel(name, field, expected, pdf):
    folder = ROOT/"data"/name/"processed"
    eq = load_files(folder,"*_eq_processed.csv")
    h = load_files(folder,"*inj*processed.csv")
    assert len(eq)==expected
    et,wt = timestamp(eq),timestamp(h)
    note = "Catalog events before magnitude filtering. Blank water bins have no valid reading."
    group = pd.Series("site",index=h.index)
    unit = "Flow (m³/min)"
    job = field=="volume_m3"
    if "injection_period" in eq:
        et=pd.to_datetime(eq.injection_period,format="mixed")
        wt=pd.to_datetime(h.source_date)
        freq="MS" if eq.injection_period.astype(str).str.len().median()==7 else "D"
        note="Source calendar periods. Orange marks periods with incomplete reporting among listed wells."
    elif name=="Musreau_Lake":
        et=(et-pd.Timedelta(hours=19)).dt.floor("D")
        wt=(wt-pd.Timedelta(hours=19)-pd.Timedelta(days=1)).dt.floor("D")
        freq="D"
        note="Production day starts at 19:00 UTC. Water shown for its recorded operating day."
    elif name=="Rotokawa":
        freq="MS";group=h.well_id;unit="Mass flow (t/h)"
        note="Pump clock timezone unresolved. Monthly trend only. Each series is one well."
    elif name=="Paradox_Valley":
        freq="MS"; note="Water grouped by source calendar month, events by UTC month. Daily readings averaged."
    elif job:
        freq="D"; unit="Reported volume (m³)"
        note="Dots are individual job / stage-group totals at processed availability times. No daily rate inferred."
    else:
        freq={"Bedretto_VALTER":"D","Grimsel_ISC":"D","Paralana":"h","EGSCollab_E1":"10min","MSEEL_MIP3H":"h","FORGE2024":"h","Aspo_HRL2015":"h"}[name]
        if name=="FORGE2024":group=h.well
        note="Water is the sample mean within each display bin. Event counts cover the full processed catalog."
    assert et.notna().all() and wt.notna().all()
    water=pd.DataFrame(dict(t=wt,v=pd.to_numeric(h[field],errors="raise"),group=group))
    counts=pd.Series(1,index=et).resample(freq).sum()
    assert counts.sum()==len(eq)
    fig,(ax,bx)=plt.subplots(2,1,sharex=True,figsize=(10,5.8),gridspec_kw={"height_ratios":[1.1,1]})
    fig.subplots_adjust(left=.12,right=.94,bottom=.20,top=.88,hspace=.16)
    fig.suptitle(name.replace("_"," "),x=.12,ha="left",fontweight="bold",fontsize=16)
    missing=negative=0
    for g,sub in water.groupby("group"):
        vals=sub.set_index("t").v.sort_index()
        means=vals.resample(freq).mean()
        missing+=int(means.isna().sum());negative+=int(vals.lt(0).sum())
        show=vals if job else means
        ax.plot(show.index,show,".",ms=4 if job else 3,label=g)
    if group.nunique()>1: ax.legend(loc="upper right",ncol=3,fontsize=8)
    incomplete=0
    if "listed_wells" in h:
        bad=h.reporting_wells.lt(h.listed_wells)
        incomplete=int(bad.sum())
        ax.scatter(wt[bad],h.loc[bad,field],s=12,facecolors="none",edgecolors="#ca6413",linewidths=.7)
    ax.set_ylabel(unit)
    edges=counts.index.append(pd.DatetimeIndex([counts.index[-1]+pd.tseries.frequencies.to_offset(freq)]))
    bx.stairs(counts.to_numpy(),edges,fill=True,color="#3b7568",linewidth=.5)
    bx.set_ylabel("Catalog events / bin")
    for a in (ax,bx):
        a.spines[["right","top"]].set_visible(False); a.grid(axis="y",alpha=.2)
    first=min(counts.index.min(),wt.min()).floor("D")
    last=max(edges[-1],wt.max()).ceil("D")
    ticks=pd.date_range(first,last,periods=6).round("D").unique()
    bx.set_xticks(dates.date2num(ticks),ticks.strftime("%Y-%m-%d"),fontsize=9)
    label={"D":"day","MS":"month","h":"hour","10min":"10 minutes"}[freq]
    fig.text(.12,.083,f"Display bin: {label}    |    {len(eq):,} catalog events    |    {len(h):,} injection records")
    fig.text(.12,.035,note,fontsize=9)
    pdf.savefig(fig)
    if name in ("Oklahoma_WestCentral","HFTS2_Boxwood","Paralana"):
        fig.savefig(OUT/f"{name}_timeline.png",dpi=300)
        fig.savefig(OUT/f"{name}_timeline.svg")
    plt.close(fig)
    return dict(dataset=name,display_bin=label,events=len(eq),water_records=len(h),missing_water_values=int(water.v.isna().sum()),negative_water_values=negative,incomplete_well_periods=incomplete,empty_water_bins_within_series=missing,peak_count=int(counts.max()),peak_bin=str(counts.idxmax()),clock_review=name=="Rotokawa")

def main():
    rows=[]
    inventory=pd.read_csv(OUT/"addition_water_inventory.csv")
    with PdfPages(OUT/"injection_event_timelines.pdf") as pdf:
        for r in inventory.query("water_status == 'retained_water_present'").itertuples():
            rows.append(panel(r.dataset,r.measurement_field,r.event_rows,pdf))
    pd.DataFrame(rows).to_csv(OUT/"timeline_checks.csv",index=False)

if __name__=="__main__":
    main()
