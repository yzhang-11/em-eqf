"""Prepare the MIP-3H job-clock and Rotokawa hourly injection catalogs."""
from pathlib import Path
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.preprocessing import estimate_mc_max_curvature


def intervals(times, cadence):
    times = pd.DatetimeIndex(times).sort_values().unique()
    groups = np.split(times, np.flatnonzero(np.diff(times) != cadence) + 1)
    return [(g[0], g[-1]) for g in groups if len(g) > 1]


def mseel(raw):
    events, flows, windows = [], [], []
    with zipfile.ZipFile(next(raw.glob('Microseismic*.zip'))) as seismic, zipfile.ZipFile(next(raw.glob('Pump*.zip'))) as pump:
        files = {int(m[1]): name for name in pump.namelist() if (m := re.search(r'Stg\s*(\d+)\.csv$', name, re.I))}
        for name in seismic.namelist():
            stage = re.search(r'Stg\s*(\d+)\.csv$', name, re.I)
            if not stage or int(stage[1]) not in files:
                continue
            stage = int(stage[1])
            eq = pd.read_csv(seismic.open(name), skiprows=[1], comment='#')
            if eq.empty:
                continue
            inj = pd.read_csv(pump.open(files[stage]),skiprows=[1],usecols=['JobTime','CFLD_RATE'])
            for frame in (inj,eq):
                frame['time_native'] = pd.to_datetime(frame.JobTime,format='%d:%m:%y:%H:%M:%S',errors='raise')
                frame['stage'] = stage
            assert eq.QC_LOC_T0.between(0,1,inclusive='left').all()
            eq['time_native'] += pd.to_timedelta(eq.QC_LOC_T0, unit='s')
            inj['flow_m3_min'] = pd.to_numeric(inj.CFLD_RATE,errors='coerce') * 0.158987294928
            inj = inj[inj.flow_m3_min.ge(0)].drop_duplicates('time_native',keep=False)
            runs = intervals(inj.time_native,pd.Timedelta(seconds=1))
            keep = np.zeros(len(eq),bool)
            for start,end in runs:
                keep |= (eq.time_native>=start)&(eq.time_native<end)
                windows.append((stage,start,end))
            eq = eq.loc[keep].rename(columns={'SP_MAGNITUDE':'magnitude'})
            eq['event_id'] = str(stage)+'_'+eq.MS_EVENT_ID.astype(str)
            events.append(eq)
            flows.append(inj)
    return pd.concat(events),pd.concat(flows),windows,'time_native'


def rotokawa(raw):
    workbook=pd.read_excel(raw/'Rotokawa_wells_data.xlsx',sheet_name=None)
    wells=[]
    for well,frame in workbook.items():
        frame=frame.rename(columns={'Time':'time_native','Flow_rate(t/h)':'flow_t_h','WHP(barg)':'pressure_barg'})
        frame['well_id']=well
        wells.append(frame)
    inj=pd.concat(wells)
    wide=inj.pivot(index='time_native',columns='well_id',values='flow_t_h')
    runs=intervals(wide.dropna().loc[lambda x: x.ge(0).all(axis=1)].index,pd.Timedelta(hours=1))
    # Accept events inside coverage under all three possible workbook clocks (UTC, NZST, NZDT).
    windows=[('all',a.tz_localize('UTC'),b.tz_localize('UTC')-pd.Timedelta(hours=13)) for a,b in runs if b-a>pd.Timedelta(hours=13)]
    events=[]
    for _,e in ET.iterparse(raw/'Rotokawa_catalog.xml',events=('end',)):
        if not e.tag.endswith('}event'):
            continue
        def preferred(tag, ref):
            return next((x for x in e.findall('{*}'+tag) if x.get('publicID')==e.findtext('{*}'+ref)),None)
        origin=preferred('origin','preferredOriginID')
        mag=preferred('magnitude','preferredMagnitudeID')
        if origin is not None and mag is not None:
            fields=[origin.findtext('{*}'+k+'/{*}value') for k in ['time','latitude','longitude','depth']]
            events.append([e.get('publicID'),*fields,mag.findtext('{*}mag/{*}value'),mag.findtext('{*}type')])
        e.clear()
    eq=pd.DataFrame(events,columns=['event_id','time_iso','latitude','longitude','depth_m','magnitude','magnitude_type'])
    # Yu et al. (2023), section 1: bounds for the three selected injection wells.
    eq=eq.loc[eq.magnitude_type.eq('ML') & pd.to_numeric(eq.latitude).between(-38.625,-38.60) & pd.to_numeric(eq.longitude).between(176.19,176.22)].copy()
    eq.time_iso=pd.to_datetime(eq.time_iso,utc=True,format='mixed')
    keep=np.zeros(len(eq),bool)
    for _,a,b in windows:
        keep |= (eq.time_iso>=a)&(eq.time_iso<b)
    return eq.loc[keep],inj,windows,'time_iso'


if __name__=='__main__':
    name=sys.argv[1]
    base=ROOT/'data'/name
    out=base/'processed'
    out.mkdir(exist_ok=True)
    eq,inj,windows,clock={'Rotokawa':rotokawa,'MSEEL_MIP3H':mseel}[name](base/'raw')
    eq=eq.assign(magnitude=pd.to_numeric(eq.magnitude,errors='coerce')).dropna(subset=['magnitude',clock]).sort_values(clock).reset_index(drop=True)
    assert eq.event_id.is_unique and np.isfinite(eq.magnitude).all()
    cuts=[eq[clock].searchsorted(eq[clock].iloc[int(len(eq)*x)]) for x in (.7,.85)]
    a,b=cuts
    eq['split']=np.repeat(['train','validation','test'],[a,b-a,len(eq)-b])
    mc,*_=estimate_mc_max_curvature(eq.magnitude.iloc[:a],plot=False)
    eq['above_train_mc']=eq.magnitude>mc
    counts=eq[eq.above_train_mc].groupby('split').size().to_dict()
    stats=dict(paired=len(eq),train_mc=float(mc),counts=counts,hydraulic_rows=len(inj),tied_event_timestamps=int(eq[clock].duplicated().sum()))
    eq.to_csv(out/(name+'_eq_processed.csv'),index=False)
    inj.to_csv(out/(name+'_inj_processed.csv'),index=False)
    pd.DataFrame(windows,columns=['group','start','end']).to_csv(out/(name+'_observation_windows.csv'),index=False)
    (out/(name+'_summary.json')).write_text(json.dumps(stats,indent=2)+'\n')
    print(name,stats)
