"""Evaluate a trained RUL artifact against held-out C-MAPSS test labels."""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from preprocessing import RAW_COLUMNS,engineer_features

def main():
    subset='FD004'; d=Path('data/raw'); test=pd.read_csv(d/f'test_{subset}.txt',sep=r'\s+',header=None,names=RAW_COLUMNS); y=pd.read_csv(d/f'RUL_{subset}.txt',sep=r'\s+',header=None).iloc[:,0].to_numpy()
    art=joblib.load('models/fd004_rul_model.joblib'); f=engineer_features(test); last=f.groupby('engine_id',as_index=False).tail(1).sort_values('engine_id'); pred=np.maximum(0,art['model'].predict(last[art['feature_cols']]))
    metrics={'mae':mean_absolute_error(y,pred),'rmse':float(np.sqrt(mean_squared_error(y,pred))),'r2':r2_score(y,pred)}
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
