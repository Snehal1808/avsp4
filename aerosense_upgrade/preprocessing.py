from __future__ import annotations
from pathlib import Path
import io
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ID_COLUMNS=['engine_id','cycle']
SETTING_COLUMNS=[f'op_setting_{i}' for i in range(1,4)]
SENSOR_COLUMNS=[f'sensor_{i}' for i in range(1,22)]
RAW_COLUMNS=ID_COLUMNS+SETTING_COLUMNS+SENSOR_COLUMNS

def load_telemetry(source) -> pd.DataFrame:
    """Load a CSV upload or NASA C-MAPSS whitespace-delimited file."""
    if hasattr(source,'read'):
        payload=source.getvalue() if hasattr(source,'getvalue') else source.read()
        df=pd.read_csv(io.BytesIO(payload))
        if not set(RAW_COLUMNS).issubset(df.columns):
            df=pd.read_csv(io.BytesIO(payload),sep=r'\s+',header=None,names=RAW_COLUMNS)
    else:
        path=Path(source)
        df=pd.read_csv(path)
        if not set(RAW_COLUMNS).issubset(df.columns):
            df=pd.read_csv(path,sep=r'\s+',header=None,names=RAW_COLUMNS)
    if not set(RAW_COLUMNS).issubset(df.columns):
        raise ValueError('Input must contain engine_id, cycle, op_setting_1..3 and sensor_1..21 (26 columns).')
    df=df[RAW_COLUMNS].copy()
    for col in RAW_COLUMNS: df[col]=pd.to_numeric(df[col],errors='coerce')
    df=df.dropna(subset=RAW_COLUMNS)
    if df.empty: raise ValueError('No valid telemetry rows were found.')
    if (df['cycle']<0).any(): raise ValueError('Cycle values must be non-negative.')
    df['engine_id']=df.engine_id.astype(int); df['cycle']=df.cycle.astype(int)
    return df.sort_values(['engine_id','cycle']).reset_index(drop=True)

def engineer_features(raw: pd.DataFrame, window:int=5) -> pd.DataFrame:
    missing=set(RAW_COLUMNS)-set(raw.columns)
    if missing: raise ValueError(f'Missing required columns: {sorted(missing)}')
    out=raw[RAW_COLUMNS].copy().sort_values(['engine_id','cycle']).reset_index(drop=True)
    grouped=out.groupby('engine_id',sort=False)
    for col in SENSOR_COLUMNS:
        out[f'{col}_roll_mean']=grouped[col].transform(lambda s:s.rolling(window,min_periods=1).mean())
        out[f'{col}_roll_std']=grouped[col].transform(lambda s:s.rolling(window,min_periods=2).std()).fillna(0)
        out[f'{col}_diff']=grouped[col].diff().fillna(0)
    return out.replace([np.inf,-np.inf],np.nan).fillna(0)

def make_engine_predictions(raw:pd.DataFrame,artifact:dict):
    featured=engineer_features(raw)
    cols=artifact['feature_cols']
    missing=set(cols)-set(featured.columns)
    if missing: raise ValueError(f'Feature mismatch. Missing: {sorted(missing)[:8]}')
    latest=featured.groupby('engine_id',as_index=False).tail(1).copy()
    values=np.maximum(0,artifact['model'].predict(latest[cols]))
    predictions=latest[['engine_id','cycle']].copy()
    predictions['predicted_RUL']=values
    predictions['health_status']=predictions.predicted_RUL.map(lambda x:'Critical' if x<=20 else ('Warning' if x<=50 else 'Healthy'))
    return predictions.sort_values('predicted_RUL').reset_index(drop=True),featured

def anomaly_feature_columns(df):
    cols=[c for c in df.columns if c.endswith(('_roll_mean','_roll_std','_diff'))]
    return cols or SENSOR_COLUMNS

def detect_anomalies(featured:pd.DataFrame, contamination:float=0.03):
    cols=anomaly_feature_columns(featured)
    X=featured[cols].replace([np.inf,-np.inf],np.nan).fillna(0)
    if len(X)<10: raise ValueError('At least 10 telemetry rows are required for anomaly detection.')
    detector=IsolationForest(n_estimators=200,contamination=contamination,random_state=42,n_jobs=-1)
    labels=detector.fit_predict(X)
    scores=-detector.score_samples(X)
    result=featured[['engine_id','cycle']+SENSOR_COLUMNS].copy()
    result['anomaly']=labels==-1; result['anomaly_score']=scores
    # Rank sensor-level deviations within this batch as inspection clues, not causal explanations.
    med=X.median(); scale=(X.quantile(.75)-X.quantile(.25)).replace(0,1)
    deviations=((X-med).abs()/scale).mean(axis=1)
    result['deviation_index']=deviations.to_numpy()
    return result,detector,cols
