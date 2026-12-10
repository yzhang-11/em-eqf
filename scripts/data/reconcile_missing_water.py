"""Reconcile missing injection values without modifying the source measurements."""
from pathlib import Path
from zipfile import ZipFile
import io
import calendar
import h5py
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data'
OUT=ROOT/'experiments/revision/injection_usability/reconciled'
OUT.mkdir(exist_ok=True,parents=True)

def bedretto():
    n='Bedretto_VALTER'
    h=pd.read_csv(DATA/n/'processed'/f'{n}_inj_processed.csv')
    h['flow_status']=np.where(h.inj_rate_m3_min.isna(),'unknown','original')
    h['resolved_rate_m3_min']=h.inj_rate_m3_min
    clock=pd.to_datetime(h.time_iso,format='mixed',utc=True).dt.as_unit('ns').astype('int64')
    with ZipFile(next((DATA/n/'raw').glob('*.zip'))) as outer:
        data=outer.read(next(s for s in outer.namelist() if s.endswith('data/HydroData.zip')))
    additional=[]
    with ZipFile(io.BytesIO(data)) as archive:
        for exp,idx in h[h.inj_rate_m3_min.isna()].groupby('hydraulic_record').groups.items():
            member=next(s for s in archive.namelist() if '__MACOSX' not in s and s.endswith('/HydroData_'+exp+'_filtered.h5'))
            with h5py.File(io.BytesIO(archive.read(member))) as a:
                g=a['df'];assert g['axis1'].attrs['kind']==b'datetime64'
                for i in range(g.attrs['nblocks']):
                    cols=list(g[f'block{i}_items'][:])
                    if b'topflow' in cols:
                        rate=pd.Series(g[f'block{i}_values'][:,cols.index(b'topflow')]*60,index=g['axis1'][:])
                        break
                else: raise ValueError(member)
            rate=rate[~rate.index.duplicated(False)]
            # Preserve valid filtered samples on their own native clock, within
            # the span of unresolved raw observations for the same experiment.
            target=clock.loc[idx]
            other=rate.loc[(rate.index>=target.min()) & (rate.index<=target.max()) &
                           ~rate.index.isin(clock[h.hydraulic_record.eq(exp)])]
            other=other[np.isfinite(other)&other.ge(0)]
            additional.append(pd.DataFrame({'hydraulic_record':exp,
                'time_iso':pd.to_datetime(other.index,unit='ns',utc=True),
                'resolved_rate_m3_min':other.values,'flow_status':'author_filtered_native_time'}))
            candidate=clock.loc[idx].map(rate)
            ok=candidate[np.isfinite(candidate)&candidate.ge(0)]
            h.loc[ok.index,'resolved_rate_m3_min']=ok
            h.loc[ok.index,'flow_status']='author_filtered'
    extra=pd.concat(additional,ignore_index=True).sort_values('time_iso')
    assert not extra.duplicated(['hydraulic_record','time_iso']).any()
    extra.to_csv(OUT/'Bedretto_additional_native_times.csv',index=False)
    print('Additional native samples:',extra.hydraulic_record.value_counts().to_dict())
    h.to_csv(OUT/f'{n}.csv',index=False)
    print(n,h.flow_status.value_counts().to_dict(), 'filtered zeros',h.query("flow_status=='author_filtered'").resolved_rate_m3_min.eq(0).sum())

def paradox():
    n='Paradox_Valley'
    h=pd.read_csv(DATA/n/'processed'/f'{n}_inj_processed.csv',parse_dates=['source_date']).set_index('source_date')
    h=h.reindex(pd.date_range(h.index.min(),h.index.max(),name='source_date'))
    h['resolved_rate_m3_min']=h.mean_inj_rate_m3_min
    h['flow_status']=np.where(h.resolved_rate_m3_min.isna(),'unknown','original')
    # USBR Envirocorp report sections 2.2, 2.5-2.7, 2.12-2.13;
    # final test to routine operations: USBR TM 85-833000-2014-45 section 2.1.1.
    # Omit boundary days, stimulation/flush and disputed operating periods.
    intervals=[('1991-07-25','1991-08-04'),('1991-09-25','1991-10-24'),('1991-11-23','1992-04-21'),
               ('1992-11-18','1992-11-30'),('1992-12-02','1993-06-03'),('1994-04-01','1994-08-12'),
               ('1995-06-01','1996-06-30')]
    for lo,hi in intervals:
        assert not h.loc[lo:hi,'mean_inj_rate_m3_min'].gt(0).any()
        mask=(h.index>=lo)&(h.index<=hi)&h.resolved_rate_m3_min.isna()
        h.loc[mask,['resolved_rate_m3_min','flow_status']]=[0.,'operation_history_zero']
    # USBR TM-86-68330-2020-07 Table B-1 explicitly lists both
    # interventions without quantitative flow. Preserve observed data if present.
    h['operation_note']=''
    for lo,hi,note in [('1992-11-17','1992-11-17','brine_flush'),
                       ('1993-09-20','1993-10-03','acid_stimulation')]:
        h.loc[lo:hi,'operation_note']=note
    h.to_csv(OUT/f'{n}.csv')
    print(n,h.flow_status.value_counts().to_dict())

def oklahoma():
    for n in ['Oklahoma_EastCentral','Oklahoma_WestCentral']:
        base=DATA/n/'processed'
        w=pd.read_csv(base/f'{n}_inj_by_well.csv',dtype={'well_id':str},parse_dates=['source_date'])
        r=pd.read_csv(OUT.parent/'occ_independent_months.csv',dtype={'well_id':str},parse_dates=['source_date']).query('dataset==@n')
        w=w.merge(r[['well_id','source_date','sum']],how='left',validate='one_to_one')
        w['flow_status']=np.where(w.volume_bbl.notna(),'original','unknown')
        for year,rows in w[w['sum'].notna()].groupby(w.source_date.dt.year):
            y=pd.read_excel(DATA/'Oklahoma_Template_Inputs/raw'/f'uic{year}.xlsx',engine='calamine',dtype={'API':str})
            y=y[y.MeasurementType.eq('METERED')&y.FluidType.str.strip().str.upper().eq('SALTWATER')&y.WellType.isin(['2DCm','2D','2DNC','SWD'])]
            for i,row in rows.iterrows():
                v=y.loc[y.API.eq(row.well_id),calendar.month_abbr[row.source_date.month]+' Vol']
                if v.eq(row['sum']).any() and pd.isna(row.volume_bbl):
                    w.at[i,'flow_status']='completed_daily_sum_matches_monthly_candidate'
        w['resolved_volume_bbl']=w.volume_bbl.fillna(w['sum'].where(w.flow_status.str.startswith('completed')))
        w.to_csv(OUT/f'{n}_wells.csv',index=False)
        m=w.groupby('source_date').agg(listed_wells=('well_id','size'),reporting_wells=('resolved_volume_bbl','count'),reported_volume_bbl=('resolved_volume_bbl',lambda s:s.sum(min_count=1)))
        original=pd.read_csv(base/f'{n}_inj_processed.csv',parse_dates=['source_date']).set_index('source_date')
        minutes=(pd.to_datetime(original.time_iso,utc=True)-original.index.tz_localize('America/Chicago').tz_convert('UTC')).dt.total_seconds()/60
        m['resolved_rate_m3_min']=m.reported_volume_bbl*.158987294928/minutes
        m['complete_listed_wells']=m.reporting_wells.eq(m.listed_wells)
        m.to_csv(OUT/f'{n}.csv')
        print(n,w.flow_status.value_counts().to_dict(),'incomplete months',(~m.complete_listed_wells).sum())
if __name__=='__main__':
    bedretto();paradox();oklahoma()
