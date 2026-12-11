import numpy as np,pandas as pd
from preprocessing import RAW_COLUMNS,engineer_features,detect_anomalies

def sample(n=30):
 d={'engine_id':[1]*n,'cycle':range(1,n+1),'op_setting_1':[0.]*n,'op_setting_2':[0.]*n,'op_setting_3':[100.]*n}
 for i in range(1,22):d[f'sensor_{i}']=np.linspace(100,110,n)
 return pd.DataFrame(d,columns=RAW_COLUMNS)
def test_feature_shape_and_no_nan():
 f=engineer_features(sample()); assert len(f)==30; assert not f.isna().any().any(); assert 'sensor_11_roll_mean' in f

def test_anomaly_output_schema():
 result,_,cols=detect_anomalies(engineer_features(sample())); assert {'anomaly','anomaly_score','deviation_index'}.issubset(result.columns); assert len(cols)>0
