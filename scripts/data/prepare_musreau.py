from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
from scipy.io import loadmat
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from src.data.preprocessing import estimate_mc_max_curvature
p=root/'data/Musreau_Lake'
out=p/'processed'
out.mkdir(exist_ok=True)
eq=pd.read_csv(p/'raw/TableS1.csv',header=None,names=['event_id','time_iso','latitude','longitude','depth_km','magnitude','dd'])
eq.time_iso=pd.to_datetime(eq.time_iso.str.strip(),utc=True)
eq=eq[eq.latitude.between(54.44,54.65)&eq.longitude.between(-118.62,-118.40)&eq.dd.eq(1)&eq.magnitude.between(-4,8)].dropna().sort_values('time_iso')
wells=[]
for w in loadmat(p/'raw/INJ.mat',simplify_cells=True)['S']:
    assert len(w['V'])==len(w['T'])
    wells.append(pd.DataFrame(dict(well_id=w['UWI'],time_iso=pd.to_datetime(np.round((w['T']-719529)*86400),unit='s',utc=True),volume_m3=w['V'],latitude=w['Slat'],longitude=w['Slon'])))
inj=pd.concat(wells).sort_values(['time_iso','well_id'])
assert not inj.duplicated(['time_iso','well_id']).any()
inj.to_csv(out/'Musreau_Lake_inj_by_well.csv',index=False)
wide=inj.pivot(index='time_iso',columns='well_id',values='volume_m3')
# Use the common reporting period, with finite daily volumes for all four wells.
wide=wide.where(wide>=0).dropna()
total=wide.sum(axis=1).rename('volume_m3').to_frame()
total['mean_flow_m3_min']=total.volume_m3/1440
total.to_csv(out/'Musreau_Lake_inj_processed.csv')
# Author getVdata interpolates the cumulative volume at reporting times.
ends=total.index[total.index.to_series().diff().eq(pd.Timedelta(days=1))]
ends=ends.as_unit('ns')
ix=ends.searchsorted(eq.time_iso,side='left')
ok=(ix<len(ends))&(eq.time_iso.to_numpy()> (ends[np.minimum(ix,len(ends)-1)]-pd.Timedelta(days=1)).to_numpy())
eq=eq[ok].reset_index(drop=True)
a,b=int(len(eq)*.7),int(len(eq)*.85)
assert eq.event_id.is_unique and eq.time_iso[a-1]<eq.time_iso[a] and eq.time_iso[b-1]<eq.time_iso[b]
mc,*_=estimate_mc_max_curvature(eq.magnitude.iloc[:a],plot=False)
eq['split']=np.repeat(['train','validation','test'],[a,b-a,len(eq)-b])
eq['above_train_mc']=eq.magnitude>mc
eq.to_csv(out/'Musreau_Lake_eq_processed.csv',index=False)
pd.DataFrame(dict(start=ends-pd.Timedelta(days=1),end=ends)).to_csv(out/'Musreau_Lake_observation_windows.csv',index=False)
summary=dict(paired=len(eq),mc=mc,counts=eq[eq.above_train_mc].groupby('split').size().to_dict(),wells=len(wells),source='https://github.com/RyanJamesSchultz/MusreauLake/tree/d4f940e206b5b992d083fb7f3a3b0133addcd5ce')
(out/'Musreau_Lake_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
