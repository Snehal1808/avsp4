"""Generate explicitly synthetic engine-like telemetry for UI/API smoke tests."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from preprocessing import RAW_COLUMNS
p=argparse.ArgumentParser(); p.add_argument('--output',default='data/sample_telemetry.csv'); p.add_argument('--engines',type=int,default=5); p.add_argument('--cycles',type=int,default=100); a=p.parse_args()
rng=np.random.default_rng(42); rows=[]
for e in range(1,a.engines+1):
 for c in range(1,a.cycles+1):
  row={'engine_id':e,'cycle':c,'op_setting_1':0.1,'op_setting_2':0.2,'op_setting_3':100.0}
  for s in range(1,22): row[f'sensor_{s}']=100+s*1.7+0.02*c*s+rng.normal(0,1)
  if e==a.engines and c>a.cycles*.8: row['sensor_11']+=(c-a.cycles*.8)*1.4
  rows.append(row)
out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows,columns=RAW_COLUMNS).to_csv(out,index=False); print(f'Wrote {len(rows)} synthetic rows to {out}')
