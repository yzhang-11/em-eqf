from pathlib import Path
import calendar
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[2];out=root/'experiments/revision/injection_usability/reconciled'
signed=pd.read_csv(out/'occ_signed_candidates.csv',dtype={'well_id':str},parse_dates=['source_date'])
records=[]
for n in ('Oklahoma_EastCentral','Oklahoma_WestCentral'):
 w=pd.read_csv(out/(n+'_wells.csv'),dtype={'well_id':str},parse_dates=['source_date']);w=w[w.flow_status.eq('unknown')]
 for year,g in w.groupby(w.source_date.dt.year):
  y=pd.read_excel(root/f'data/Oklahoma_Template_Inputs/raw/uic{year}.xlsx',engine='calamine',dtype={'API':str})
  y=y[y.MeasurementType.eq('METERED')&y.FluidType.str.strip().str.upper().eq('SALTWATER')&y.WellType.isin(['2DCm','2D','2DNC','SWD'])]
  for r in g.itertuples():
   vals=pd.to_numeric(y.loc[y.API.eq(r.well_id),calendar.month_abbr[r.source_date.month]+' Vol'],errors='coerce')
   vals=set(vals[vals.ge(0)&np.isfinite(vals)].tolist())
   s=signed[signed.well_id.eq(r.well_id)&signed.source_date.eq(r.source_date)]
   vals.update(s.signed_volume)
   records.append(dict(dataset=n,well_id=r.well_id,source_date=r.source_date,listed_min_bbl=min(vals) if vals else None,listed_max_bbl=max(vals) if vals else None,reported_state=('positive_in_all_candidates' if vals and min(vals)>0 else 'zero_positive_conflict' if 0 in vals and max(vals)>0 else 'unknown'),accepted_form_ids='|'.join(map(str,s.entry_id.unique()))))
a=pd.DataFrame(records);a.to_csv(out/'occ_missing_activity.csv',index=False);print(a.groupby(['dataset','reported_state']).size())
