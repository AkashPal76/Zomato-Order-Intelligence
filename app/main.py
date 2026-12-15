import json, time
from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
from app.support import Assistant

app=FastAPI(title='Zomato Order Intelligence API'); eta=joblib.load('models/eta_pipeline.joblib'); cancel=joblib.load('models/cancel_pipeline.joblib'); threshold=json.loads(Path('models/cancel_threshold.json').read_text())['threshold']; assistant=Assistant()
class Order(BaseModel):
    order_id:int=1; customer_id:int=1; restaurant_id:int=1; order_ts:str='2026-02-01 20:00'; city:str='Bengaluru'; items:int=Field(ge=1); order_value_inr:float; distance_km:float; prep_time_min:float; rider_load:float; weather:Literal['clear','rain','heavy_rain']; payment_mode:str='upi'; promo_used:int=0
class Question(BaseModel): question:str
def frame(x): return pd.DataFrame([x.model_dump()])
def log(endpoint,pred,latency):
 Path('logs').mkdir(exist_ok=True)
 with open('logs/predictions.jsonl','a',encoding='utf-8') as f:
  f.write(json.dumps({'timestamp':time.time(),'model_version':'v1','endpoint':endpoint,'prediction':pred,'confidence':1.0,'latency_ms':latency})+'\n')
@app.get('/')
def root(): return {'message':'Zomato Order Intelligence API'}
@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/info')
def info(): return {'models':['eta_pipeline','cancel_pipeline'],'model_version':'v1','features':'shared src.features.build_features'}
@app.post('/predict/eta')
def eta_predict(x:Order):
 t=time.perf_counter(); p=float(eta.predict(frame(x))[0]); ms=(time.perf_counter()-t)*1000; log('/predict/eta',p,ms); return {'eta_minutes':p,'model_version':'v1'}
@app.post('/predict/cancel-risk')
def cancel_predict(x:Order):
 t=time.perf_counter(); p=float(cancel.predict_proba(frame(x))[0,1]); flag=int(p>=threshold); ms=(time.perf_counter()-t)*1000; log('/predict/cancel-risk',flag,ms); return {'cancel_probability':p,'flag':flag,'threshold':threshold,'model_version':'v1'}
@app.post('/support/ask')
def support(x:Question): return assistant.answer(x.question)
