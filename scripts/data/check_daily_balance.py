import calendar
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2]
out=root/'experiments/revision/injection_usability/reconciled'
ws=[]
for n in ('Grant','Logan','Major','Pawnee','Payne'):
 name='Oklahoma_'+n
 w=pd.read_csv(root/f'data/{name}/processed/{name}_inj_by_well.csv',parse_dates=['source_date'],dtype={'well_id':str})
 w['dataset']=name;ws.append(w)
w=pd.concat(ws,ignore_index=True);w['month']=w.source_date.dt.to_period('M')
checks=[]
for year,holes in w[w.volume_bbl.isna()].groupby(w.source_date.dt.year):
 y=pd.read_excel(root/f'data/Oklahoma_Template_Inputs/raw/uic{year}.xlsx',engine='calamine',dtype={'API':str})
 y=y[y.FluidType.str.strip().str.upper().eq('SALTWATER')&y.MeasurementType.eq('METERED')&y.WellType.isin(['2DCm','2D','2DNC','SWD'])]
 d=pd.read_excel(root/f'data/US_Disposal_Inputs/raw/occ{year}.xlsx',engine='calamine',usecols=['API','Report_Date','Volume_BPD'],dtype={'API':str})
 d=d[d.API.isin(holes.well_id)].copy();d['day']=pd.to_datetime(d.Report_Date).dt.normalize()
 for (api,month),h in holes.groupby(['well_id','month']):
  dayrows=w[w.well_id.eq(api)&w.month.eq(month)]
  assert dayrows.source_date.is_unique
  total=pd.to_numeric(y.loc[y.API.eq(api),calendar.month_abbr[month.month]+' Vol'],errors='coerce').dropna().unique()
  known=dayrows.volume_bbl.sum()
  for r in h.itertuples():
   vals=pd.to_numeric(d.loc[d.API.eq(api)&d.day.eq(r.source_date),'Volume_BPD'],errors='coerce').dropna().unique()
   v=np.nan
   if len(total)==1 and total[0]>=known and ((len(dayrows)==month.days_in_month and len(h)==1) or total[0]==known):
    residual=total[0]-known
    if residual in vals:v=residual
   checks.append(dict(dataset=r.dataset,well_id=api,source_date=str(r.source_date.date()),monthly_candidates='|'.join(map(str,total)),observed_subtotal=known,daily_candidates='|'.join(map(str,vals)),resolved_bbl=v))
a=pd.DataFrame(checks);a.to_csv(out/'occ_daily_balance.csv',index=False);print(a.groupby('dataset').resolved_bbl.agg(['count','size','sum']))
