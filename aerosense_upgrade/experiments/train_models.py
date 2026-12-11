"""Train RUL XGBoost and Isolation Forest artifacts from NASA C-MAPSS FD data."""
from pathlib import Path
import argparse, json, joblib
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import IsolationForest
from xgboost import XGBRegressor
from preprocessing import RAW_COLUMNS, SENSOR_COLUMNS, engineer_features

def read_fd(path): return pd.read_csv(path,sep=r'\s+',header=None,names=RAW_COLUMNS)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='data/raw'); p.add_argument('--subset',default='FD004'); p.add_argument('--output-dir',default='models'); args=p.parse_args()
    data=Path(args.data_dir); subset=args.subset.upper(); train=read_fd(data/f'train_{subset}.txt'); test=read_fd(data/f'test_{subset}.txt'); rul=pd.read_csv(data/f'RUL_{subset}.txt',sep=r'\s+',header=None,names=['RUL'])
    train['RUL']=train.groupby('engine_id').cycle.transform('max')-train.cycle
    # Standard capped-RUL target is configurable and avoids overemphasizing early-life cycles.
    train['RUL']=train.RUL.clip(upper=125)
    feat_train=engineer_features(train); feat_test=engineer_features(test)
    feature_cols=[c for c in feat_train.columns if c not in RAW_COLUMNS+['RUL']]
    X=feat_train[feature_cols]; y=feat_train.RUL
    model=XGBRegressor(n_estimators=650,max_depth=6,learning_rate=.035,subsample=.85,colsample_bytree=.85,reg_lambda=2,objective='reg:squarederror',random_state=42,n_jobs=-1)
    model.fit(X,y)
    latest=feat_test.groupby('engine_id',as_index=False).tail(1).sort_values('engine_id')
    y_true=rul.RUL.to_numpy(); y_pred=np.maximum(0,model.predict(latest[feature_cols]))
    if len(y_true)!=len(y_pred): raise ValueError('RUL file length does not match number of test engines.')
    metrics={'subset':subset,'engines_tested':len(y_true),'mae':float(mean_absolute_error(y_true,y_pred)),'rmse':float(np.sqrt(mean_squared_error(y_true,y_pred))),'r2':float(r2_score(y_true,y_pred))}
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    joblib.dump({'model':model,'feature_cols':feature_cols,'target_cap':125,'subset':subset},out/'fd004_rul_model.joblib')
    # Isolation Forest baseline is trained on engineered training telemetry, without labels.
    anomaly_cols=[c for c in feature_cols if c.endswith(('_roll_mean','_roll_std','_diff'))]
    detector=IsolationForest(n_estimators=250,contamination=.03,random_state=42,n_jobs=-1).fit(feat_train[anomaly_cols].replace([np.inf,-np.inf],np.nan).fillna(0))
    joblib.dump({'model':detector,'feature_cols':anomaly_cols,'subset':subset},out/'isolation_forest.joblib')
    Path('reports').mkdir(exist_ok=True); Path('reports/training_metrics.json').write_text(json.dumps(metrics,indent=2))
    pd.DataFrame({'engine_id':latest.engine_id,'actual_RUL':y_true,'predicted_RUL':y_pred}).to_csv('reports/test_predictions.csv',index=False)
    print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
