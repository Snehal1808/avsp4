from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
from preprocessing import load_telemetry, make_engine_predictions, detect_anomalies, SENSOR_COLUMNS
from backend.storage import init_db, save_observations, load_history, load_alerts

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/'models'/'fd004_rul_model.joblib'
ANOMALY_PATH=ROOT/'models'/'isolation_forest.joblib'
st.set_page_config(page_title='AeroSense | Predictive Maintenance',page_icon='✈️',layout='wide')
init_db()
st.markdown("<style>.stApp{background:#0b1220;color:#e8eef8}.block-container{padding-top:2rem}.hero{padding:1.2rem 1.5rem;border-radius:14px;background:linear-gradient(110deg,#132b48,#243b55);border:1px solid #34516f;margin-bottom:1rem}.hero h1{color:#fff;margin:0}.hero p{color:#c5d5e8;margin:.3rem 0 0}</style>",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>✈️ AeroSense</h1><p>AI-assisted engine health monitoring and predictive maintenance research demonstrator</p></div>',unsafe_allow_html=True)
st.caption('Research prototype using NASA C-MAPSS turbofan data and explicitly labelled synthetic telemetry. Not certified for aircraft operational decisions.')
with st.sidebar:
    st.header('Telemetry input')
    uploaded=st.file_uploader('Upload telemetry CSV',type=['csv'])
    st.caption('Accepts NASA C-MAPSS whitespace-format files or CSV with engine_id, cycle, op_setting_1..3 and sensor_1..21.')
    demo=st.checkbox('Use generated demonstration telemetry',value=not bool(uploaded))
    run=st.button('Analyze telemetry',type='primary',use_container_width=True)
    st.divider(); st.write('Model artifacts')
    st.write('RUL:', 'available' if MODEL_PATH.exists() else 'not trained yet')
    st.write('Anomaly:', 'available' if ANOMALY_PATH.exists() else 'fit-on-upload baseline')

@st.cache_data
def demo_data():
    import numpy as np
    rng=np.random.default_rng(17); rows=[]
    for engine in range(1,7):
        for cycle in range(1,121):
            row={'engine_id':engine,'cycle':cycle,'op_setting_1':0.0,'op_setting_2':0.0,'op_setting_3':100.0}
            for s in range(1,22):
                base=100+2*s + rng.normal(0,1.5)
                degradation=(cycle/120)*(0.04*s)
                row[f'sensor_{s}']=base+degradation+rng.normal(0,.4)
            if engine==6 and cycle>95: row['sensor_11']+= (cycle-95)*1.8
            rows.append(row)
    return pd.DataFrame(rows)

if run:
    try:
        raw=load_telemetry(uploaded) if uploaded is not None else demo_data()
        st.session_state['raw']=raw
        if MODEL_PATH.exists():
            import joblib
            artifact=joblib.load(MODEL_PATH)
            predictions,featured=make_engine_predictions(raw,artifact)
            st.session_state['predictions']=predictions
        else:
            featured=raw.copy()
            st.warning('RUL model not found. Run `python experiments/train_models.py --data-dir data/raw` to train it. RUL estimates are therefore not shown.')
        anomalies,detector,anomaly_features=detect_anomalies(featured)
        st.session_state['anomalies']=anomalies
        save_observations(anomalies)
        st.success(f'Analyzed {len(raw):,} telemetry rows across {raw.engine_id.nunique()} engine(s).')
    except Exception as exc:
        st.error(f'Analysis failed: {exc}')

raw=st.session_state.get('raw')
if raw is None:
    st.info('Upload a telemetry file or select the generated demonstration data, then click **Analyze telemetry**.')
    st.stop()

pred=st.session_state.get('predictions')
anom=st.session_state.get('anomalies')
latest=raw.sort_values('cycle').groupby('engine_id').tail(1)
alerts=int(anom['anomaly'].sum()) if anom is not None else 0
c1,c2,c3,c4=st.columns(4)
c1.metric('Engines monitored',f'{raw.engine_id.nunique():,}')
c2.metric('Telemetry observations',f'{len(raw):,}')
c3.metric('Anomalous observations',f'{alerts:,}')
c4.metric('RUL model','Ready' if pred is not None else 'Not trained')
t1,t2,t3,t4=st.tabs(['Fleet overview','Engine explorer','Anomaly analysis','History & guidance'])
with t1:
    st.subheader('Latest sensor readings')
    sensor=st.selectbox('Sensor trend',SENSOR_COLUMNS,index=10)
    fig=px.line(raw,x='cycle',y=sensor,color='engine_id',title=f'{sensor} by engine',template='plotly_dark')
    st.plotly_chart(fig,use_container_width=True)
    if pred is not None:
        st.subheader('Remaining useful life estimates')
        st.dataframe(pred.sort_values('predicted_RUL'),use_container_width=True,hide_index=True)
with t2:
    engine=int(st.selectbox('Select engine',sorted(raw.engine_id.unique())))
    part=raw[raw.engine_id==engine].sort_values('cycle')
    fig=px.line(part,x='cycle',y=SENSOR_COLUMNS,title=f'Engine {engine} sensor telemetry',template='plotly_dark')
    st.plotly_chart(fig,use_container_width=True)
    if pred is not None:
        row=pred[pred.engine_id==engine]
        if not row.empty: st.metric('Estimated RUL (cycles)',f"{row.iloc[0].predicted_RUL:.1f}")
with t3:
    st.subheader('Unsupervised anomaly screening')
    st.caption('The detector is fitted to the supplied batch when no persisted detector is available. Scores are relative anomaly indicators, not fault probabilities.')
    st.dataframe(anom[anom.anomaly].sort_values('anomaly_score',ascending=False).head(100),use_container_width=True,hide_index=True)
    if not anom.empty:
        fig=px.scatter(anom,x='cycle',y='anomaly_score',color='anomaly',hover_data=['engine_id'],template='plotly_dark',title='Anomaly score over cycles')
        st.plotly_chart(fig,use_container_width=True)
with t4:
    st.subheader('Recent stored observations')
    st.dataframe(load_history(200),use_container_width=True,hide_index=True)
    st.subheader('Engineering interpretation')
    st.markdown('- Review sensor trends and operating conditions before interpreting an alert.\n- Check data quality, missing values, and sensor calibration.\n- Treat model outputs as decision-support research signals only.\n- Validate any fault hypothesis against maintenance records and qualified engineering review.')
