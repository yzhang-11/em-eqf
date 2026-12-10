from pathlib import Path
import re,calendar
from zipfile import ZipFile
import fitz,pandas as pd
base=Path(__file__).resolve().parents[2]/'experiments/revision/injection_usability/reconciled'
months=list(calendar.month_abbr[1:])
rows=[]
with ZipFile(base/'occ_accepted_forms.zip') as archive:
 for member in sorted(n for n in archive.namelist() if n.endswith('.pdf')):
  for pg in fitz.open(stream=archive.read(member),filetype="pdf"):
   s=' '.join(pg.get_text().split())
   year=re.search(r'Year: (20\d{2}) ACCEPTED',s)
   api=re.search(r'Injection Data API: (35\d{12}) Well Name:',s)
   if not (year and api and 'Well Data' in s):continue
   table=s.split('Injection Data',1)[1].split('Well Data',1)[0]
   vals=re.findall(r'\b('+'|'.join(m.upper() for m in months)+r')\s+(?:(SALTWATER METERED)\s+)?([\d,]+)\s+([\d,]+)(?=\s|$)',table)
   if len(vals)!=12 or len({r[0] for r in vals})!=12:continue
   if any(not kind and (psi!='0' or vol!='0') for _,kind,psi,vol in vals):continue
   total=sum(int(v.replace(',','')) for _,_,_,v in vals)
   footer=s.split('Well Data',1)[1];last=footer.split(api[1])[-1].split('Page')[0]
   nums=re.findall(r'\b[\d,]+\b',last)
   if len(nums)<6 or int(nums[-6].replace(',',''))!=total:continue
   for month,kind,psi,vol in vals:
    rows.append(dict(well_id=api[1][:10],source_date=f'{year[1]}-{months.index(month.title())+1:02}-01',signed_volume=int(vol.replace(',','')),explicit_water=bool(kind),entry_id=Path(member).stem,annual_total=total,page=pg.number+1))
all_rows=pd.DataFrame(rows)
well=pd.concat([pd.read_csv(f,dtype={'well_id':str}) for f in base.glob('Oklahoma_*_wells.csv')])
result=well[well.flow_status.eq('unknown')].merge(all_rows,on=['well_id','source_date'])
result.to_csv(base/'occ_signed_candidates.csv',index=False)
print('scoped rows/wellmonths',len(result),result.groupby(['well_id','source_date']).ngroups,'positive',len(result.query('signed_volume>0')))
