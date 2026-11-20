"""Check clocks and period membership of the retained induced catalogs."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/revision/injection_usability'
def dt(x):
    return pd.to_datetime(x,format='mixed',utc=True).dt.as_unit('ns')
def within(t,starts,ends,right_closed=True):
    bounds=pd.DataFrame({'lo':np.asarray(starts),'hi':np.asarray(ends)}).sort_values('lo')
    ix=np.searchsorted(bounds.lo,t,side='right')-1
    hi=bounds.hi.to_numpy()[ix.clip(min=0)]
    return (ix>=0)&((t<=hi) if right_closed else (t<hi))
def check(n):
    p=ROOT/'data'/n/'processed'
    read=lambda suffix: pd.read_csv(p/(n+suffix),low_memory=False)
    if n=='EGSCollab_E1':
        all_n=matched=0
        for f in p.glob('*_eq_processed.csv'):
            e=dt(pd.read_csv(f).time_iso)
            w=dt(pd.read_csv(str(f).replace('_eq_processed','_inj_1min_processed')).time_iso)
            assert w.diff().dropna().eq(pd.Timedelta(minutes=1)).all()
            matched+=e.between(w.min(),w.max(),inclusive='left').sum();all_n+=len(e)
        return [n,'minute window; pump interpreted as UTC',all_n,matched,None,None]
    e=read('_eq_processed.csv'); w=read('_inj_processed.csv')
    delta=None; wrong=None
    if 'injection_period' in e:
        zone='America/Denver' if n.startswith('Raton_') else 'America/Chicago'
        t=dt(e.time_iso)
        daily=len(str(e.injection_period.iloc[0]))==10
        fmt='%Y-%m-%d' if daily else '%Y-%m'
        expected=t.dt.tz_convert(zone).dt.strftime(fmt)
        begin=pd.to_datetime(w.source_date)
        end=begin+(pd.DateOffset(days=1) if daily else pd.offsets.MonthBegin(1))
        invalid_end=(end.ne(pd.to_datetime(w.period_end_exclusive)) | end.dt.tz_localize(zone).dt.tz_convert('UTC').ne(dt(w.time_iso)))
        wrong=int(invalid_end.sum())
        ok=expected.eq(e.injection_period)&expected.isin(begin.dt.strftime(fmt))
        delta=int(t.dt.strftime(fmt).ne(expected).sum())
        kind=('daily' if daily else 'monthly')+'; '+zone
    elif n in ['Bedretto_VALTER','MSEEL_MIP3H','Grimsel_ISC','Paralana']:
        b=read('_observation_windows.csv')
        group={'Bedretto_VALTER':'hydraulic_record','MSEEL_MIP3H':'stage'}.get(n,'experiment')
        if 'group' in b:b=b.rename(columns={'group':group})
        native='time_native_ms' in e
        key='time_native_ms' if native else ('time_native' if 'time_native' in e else 'time_iso')
        encode=lambda s: s if native else dt(s).astype('int64')
        lo='start_native_ms' if native else 'start';hi='end_native_ms' if native else 'end'
        ok=pd.Series(False,index=e.index)
        for g,ef in e.groupby(group):
            win=b[b[group].eq(g)]
            if len(win):ok.loc[ef.index]=within(encode(ef[key]).to_numpy(),encode(win[lo]),encode(win[hi]))
        kind='same job clock/window' if n!='Bedretto_VALTER' else 'UTC hydraulic window'
    elif n=='Musreau_Lake':
        t=dt(e.time_iso);end=dt(w.time_iso);assert end.dt.hour.eq(19).all()
        i=end.searchsorted(t); upper=end.iloc[np.minimum(i,len(end)-1)].reset_index(drop=True)
        ok=(i<len(end)) & t.gt(upper-pd.Timedelta(days=1)) & t.le(upper)
        delta=int(t.dt.date.ne((t-pd.Timedelta(hours=19)).dt.date).sum())
        kind='daily interval ending 19:00 UTC under processed clock'
    elif n in ['Aspo_HRL2015','FORGE2024']:
        paired=read('_eq_paired_processed.csv') if n=='FORGE2024' else e
        t=dt(paired.time_iso); w['t']=dt(w.time_iso)
        b=w.groupby('hydraulic_record').t.agg(['min','max'])
        pad=pd.Timedelta(seconds=1 if n=='Aspo_HRL2015' else 0)
        valid=t.ge(paired.hydraulic_record.map(b['min'])-pad)&t.le(paired.hydraulic_record.map(b['max']))
        ok=e.event_id.isin(paired.loc[valid,'event_id'])
        kind='UTC record span; fixed MST for FORGE pump' if n=='FORGE2024' else 'UTC event ID / Unix pump; 1 s bins'
    elif n=='Paradox_Valley':
        keys=pd.to_datetime(w.loc[w.mean_inj_rate_m3_min.notna(),'source_date']).dt.date
        t=dt(e.time_iso); local=t.dt.tz_convert('America/Denver').dt.date
        ok=t.dt.date.isin(keys)&local.isin(keys)
        delta=int(t.dt.date.ne(local).sum());kind='date only; coverage under UTC and Denver'
    elif n=='Rotokawa':
        kind='unresolved pump timezone';ok=pd.Series(pd.NA,index=e.index)
    elif n=='Ohio_Harrison':
        b=read('_observation_windows.csv');ok=pd.Series(False,index=e.index)
        for g,ef in e.groupby('pad'):
            s=b[b['pad'].eq(g)]
            ok.loc[ef.index]=within(dt(ef.time_iso).astype('int64').to_numpy(),dt(s.start).astype('int64'),dt(s.end_exclusive).astype('int64'),False)
        kind='pad / local job dates only'
    elif n=='HFTS2_Boxwood':
        ok=pd.Series(False,index=e.index)
        for g,ef in e.groupby('well_id'):
            r=w[w.APINumber.eq(g)].iloc[0]
            start=pd.Timestamp(r.JobStartDate).tz_localize('America/Chicago')
            end=pd.Timestamp(r.JobEndDate).tz_localize('UTC')
            ok.loc[ef.index]=dt(ef.time_iso).between(start,end,inclusive='left')
        kind='well / intersection of candidate job clocks'
    elif n=='HFTS1_Sugg':
        ok=pd.Series(False,index=e.index); lags=[]
        for r in w.itertuples():
            ef=e[e.well_id.eq(r.well_id)&e.stage.between(r.first_stage,r.last_stage)]
            lag=(dt(ef.time_iso).dt.tz_convert('America/Chicago').dt.tz_localize(None).dt.normalize()-pd.Timestamp(r.stim_date)).dt.days
            lags.extend(lag.tolist());ok.loc[ef.index]=dt(ef.time_iso).lt(dt(pd.Series([r.time_iso])).iloc[0])
        kind=f'well/stage group only; event minus source date {min(lags)}..{max(lags)} days'
    return [n,kind,len(e),int(ok.sum()) if ok.notna().any() else None,wrong,delta]
names=pd.read_csv(OUT/'addition_water_inventory.csv').query("water_status == 'retained_water_present'").dataset
rows=[check(n) for n in names]
res=pd.DataFrame(rows,columns=['dataset','check','events','matching_events','incorrect_report_end','changed_period_under_alternate_clock'])
res.to_csv(OUT/'clock_alignment.csv',index=False)
print(res.to_string(index=False))
