from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from preprocessing import make_engine_predictions, detect_anomalies
from backend.schemas import PredictionRequest
ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title='AeroSense Inference API',version='1.0.0',description='Research prototype for engine telemetry anomaly screening and RUL inference.')
@app.get('/health')
def health(): return {'status':'ok','rul_model_available':(ROOT/'models/fd004_rul_model.joblib').exists()}
@app.post('/v1/analyze')
def analyze(request:PredictionRequest):
    try:
        raw=pd.DataFrame([r.model_dump() for r in request.rows])
        anomalies,_,_=detect_anomalies(raw)
        result={'engines':int(raw.engine_id.nunique()),'observations':len(raw),'anomalies':anomalies[anomalies.anomaly][['engine_id','cycle','anomaly_score','deviation_index']].to_dict('records'),'rul_predictions':[]}
        path=ROOT/'models/fd004_rul_model.joblib'
        if path.exists():
            artifact=joblib.load(path); pred,_=make_engine_predictions(raw,artifact); result['rul_predictions']=pred.to_dict('records')
        return result
    except Exception as exc: raise HTTPException(status_code=400,detail=str(exc)) from exc
