from pathlib import Path
import io,json,sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from src.data.preprocessing import estimate_mc_max_curvature
site=sys.argv[1] if len(sys.argv)>1 else 'Grimsel_ISC'
if site not in {'Paralana','Grimsel_ISC'}: raise ValueError(site)
base=root/'data'/site
out=base/'processed'
out.mkdir(exist_ok=True)
events=[]
windows=[]
injfile=out/f'{site}_inj_processed.csv'
for n,path in enumerate(sorted((base/'raw').glob('*.mat'))):
    mat=loadmat(path,simplify_cells=True)
    cat,inj=mat['S']['cat'],mat['S']['inj']
    stream=io.BytesIO(mat['__function_workspace__'].tobytes())
    stream.seek(8)
    reader=MatFile5Reader(stream,byte_order='<')
    reader.initialize_read()
    header,_=reader.read_var_header()
    cells=reader.read_var_array(header)['MCOS'][0,0]['arr'][0].ravel()
    t=np.asarray(cells[2]).real.ravel()
    u=np.asarray(cells[3]).real.ravel()
    assert len(t)==len(cat['mag']) and len(u)==len(inj['rate'])
    assert ''.join(inj['units'])=='m3/min'
    flow=pd.DataFrame(dict(time_native_ms=u,flow_m3_min=inj['rate'])).dropna().sort_values('time_native_ms').drop_duplicates('time_native_ms',keep=False)
    flow['experiment']=path.stem
    flow.to_csv(injfile,index=False,mode='w' if n==0 else 'a',header=n==0)
    u=flow.time_native_ms.to_numpy()
    gap=np.diff(u)
    # Allow normal sampling jitter, break before missing samples.
    valid=(gap<=1.5*np.median(gap)) & (flow.flow_m3_min.to_numpy()[:-1]>=0) & (flow.flow_m3_min.to_numpy()[1:]>=0)
    boundaries=np.flatnonzero(np.diff(np.r_[False,valid,False]))
    for start,end in boundaries.reshape(-1,2):
        windows.append((path.stem,u[start],u[end]))
    ix=np.searchsorted(u,t,side='right')-1
    paired=(ix>=0)&(ix<len(valid))&valid[np.clip(ix,0,len(valid)-1)]
    frame=pd.DataFrame(dict(time_native_ms=t,magnitude=cat['mag'],local_axis_1=cat['lat'],local_axis_2=cat['lon'],local_axis_3=cat['dep'],experiment=path.stem,event_id=[path.stem+'_'+str(i) for i in range(len(t))]))
    if site=='Paralana':
        frame=frame.rename(columns={'local_axis_1':'latitude','local_axis_2':'longitude','local_axis_3':'source_depth'})
    events.append(frame[paired].dropna())
df=pd.concat(events).sort_values('time_native_ms').reset_index(drop=True)
a,b=int(.7*len(df)),int(.85*len(df))
assert df.time_native_ms[a-1]<df.time_native_ms[a] and df.time_native_ms[b-1]<df.time_native_ms[b]
df['split']=np.repeat(['train','validation','test'],[a,b-a,len(df)-b])
mc,*_=estimate_mc_max_curvature(df.magnitude[:a],plot=False)
df['above_train_mc']=df.magnitude>mc
counts=df[df.above_train_mc].groupby('split').size().to_dict()
df.to_csv(out/f'{site}_eq_processed.csv',index=False)
pd.DataFrame(windows,columns=['experiment','start_native_ms','end_native_ms']).to_csv(out/f'{site}_observation_windows.csv',index=False)
summary=dict(paired_events=len(df),train_mc=mc,counts=counts,experiments=len(events),time_basis='Shared author MAT native datetime milliseconds; timezone unspecified. Use within experiment elapsed time.',source=('https://github.com/RyanJamesSchultz/ORACLE/tree/9e59a42a6c19e4712533ad15e17275ee5bae7448' if site=='Paralana' else 'https://github.com/RyanJamesSchultz/CAPugl/tree/7780d5ad9328f9e2771bcc08aff94896d448daef'))
(out/f'{site}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
