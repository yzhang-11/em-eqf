from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'experiments/revision/injection_usability'
needs=[]
for n in ['Oklahoma_EastCentral','Oklahoma_WestCentral']:
 w=pd.read_csv(root/f'data/{n}/processed/{n}_inj_by_well.csv',dtype={'well_id':str})
 needs.append(w[w.volume_bbl.isna()].assign(dataset=n))
w=pd.concat(needs);w['source_date']=pd.to_datetime(w.source_date)
results=[]
for y,g in w.groupby(w.source_date.dt.year):
 path=root/f'data/US_Disposal_Inputs/raw/occ{y}.xlsx'
 if not path.exists():continue
 d=pd.read_excel(path,engine='calamine',usecols=['API','Report_Date','Volume_BPD'],dtype={'API':str})
 d=d[d.API.isin(g.well_id)].copy()
 if d.empty:continue
 d['day']=pd.to_datetime(d.Report_Date).dt.normalize()
 v=pd.to_numeric(d.Volume_BPD,errors='coerce')
 d['v']=v.where(np.isfinite(v)&v.ge(0))
 per=d.groupby(['API','day']).v.agg(['nunique','max'])
 per['v']=per['max'].where(per['nunique'].eq(1))
 per=per.reset_index();per['month']=per.day.dt.to_period('M').dt.to_timestamp()
 m=per.groupby(['API','month']).v.agg(['count','sum']).reset_index()
 m=m[m['count'].eq(m.month.dt.days_in_month)]
 hits=g.merge(m,left_on=['well_id','source_date'],right_on=['API','month'])
 results.append(hits)
r=pd.concat(results,ignore_index=True) if results else pd.DataFrame(columns=['dataset','well_id','source_date','sum','count'])
r[['dataset','well_id','source_date','sum','count']].to_csv(out/'occ_independent_months.csv',index=False)
print('complete alternate reports',len(r),r.dataset.value_counts().to_dict())
