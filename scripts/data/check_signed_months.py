from pathlib import Path
import pandas as pd, numpy as np,calendar
root=Path(__file__).resolve().parents[2]
data=root/'data'; out=root/'experiments/revision/injection_usability/reconciled'
c=pd.read_csv(out/'occ_signed_candidates.csv',dtype={'well_id':str},parse_dates=['source_date'])
rows=[]
for year,g in c.groupby(c.source_date.dt.year):
 y=pd.read_excel(data/f'Oklahoma_Template_Inputs/raw/uic{year}.xlsx',engine='calamine',dtype={'API':str})
 y=y[y.MeasurementType.eq('METERED')&y.FluidType.str.strip().str.upper().eq('SALTWATER')&y.WellType.isin(['2DCm','2D','2DNC','SWD'])]
 d=pd.read_excel(data/f'US_Disposal_Inputs/raw/occ{year}.xlsx',engine='calamine',usecols=['API','Report_Date','Volume_BPD'],dtype={'API':str})
 d=d[d.API.isin(g.well_id)];d=d.assign(day=pd.to_datetime(d.Report_Date).dt.normalize())
 d=d.assign(v=pd.to_numeric(d.Volume_BPD,errors='coerce'));d=d[d.v.ge(0)&np.isfinite(d.v)]
 per=d.groupby(['API','day']).v.agg(['nunique','max']).reset_index()
 for (api,month),k in g.groupby(['well_id','source_date']):
  source=y.loc[y.API.eq(api),calendar.month_abbr[month.month]+' Vol'].dropna().unique()
  days=per[per.API.eq(api)&per.day.dt.to_period('M').eq(month.to_period('M'))]
  good=days[days['nunique'].eq(1)]
  lower=good['max'].sum()
  possible=[v for v in source if v>=lower]
  values=k.signed_volume.unique()
  verified=(len(values)==1 and len(possible)==1 and values[0]==possible[0] and lower>0 and len(days)==len(good) and (len(good)<month.days_in_month or lower==values[0]))
  rows.append(dict(well_id=api,source_date=month.strftime('%Y-%m-%d'),signed_candidates='|'.join(map(str,values)),workbook_candidates='|'.join(map(str,source)),daily_report_days=len(good),daily_subtotal=lower,entry_ids='|'.join(map(str,k.entry_id.unique())),verified=verified))
audit=pd.DataFrame(rows);audit.to_csv(out/'occ_signed_checks.csv',index=False)
print(audit.verified.value_counts());print(audit[audit.verified].head())
