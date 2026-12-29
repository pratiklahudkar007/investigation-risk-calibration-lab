from pathlib import Path
import csv,io
from fastapi import FastAPI,Query,HTTPException
from fastapi.responses import FileResponse,Response
from calibration import evaluate,fit_models,SCENARIOS,METHODS

ROOT=Path(__file__).parent
app=FastAPI(title='Investigation Risk Calibration Lab')
MODELS=fit_models()
def run(scenario,review_cost,miss_cost,capacity):
    if scenario not in SCENARIOS: raise HTTPException(422,'Unknown scenario')
    if not 0<review_cost<miss_cost: raise HTTPException(422,'Review cost must be positive and below miss cost')
    return evaluate(scenario,review_cost,miss_cost,capacity,models=MODELS)

@app.get('/api/evaluate')
def get(scenario:str='stable',review_cost:float=Query(15,gt=0,le=1000),miss_cost:float=Query(100,gt=0,le=10000),capacity:int=Query(1000,ge=0,le=4000)):
    return run(scenario,review_cost,miss_cost,capacity)

@app.get('/api/queue.csv')
def csv_queue(scenario:str='stable',method:str='platt',review_cost:float=Query(15,gt=0,le=1000),miss_cost:float=Query(100,gt=0,le=10000),capacity:int=Query(1000,ge=0,le=4000)):
    if method not in METHODS: raise HTTPException(422,'Unknown review method')
    d=run(scenario,review_cost,miss_cost,capacity)['methods'][method]['decision']
    # Preview includes only first 100 selected cases and simulated outcomes for retrospective evaluation.
    out=io.StringIO(); writer=csv.DictWriter(out,fieldnames=['case','probability','synthetic_outcome']);writer.writeheader();writer.writerows(d['rows'])
    return Response(out.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=synthetic-review-preview.csv'})

@app.get('/')
def home(): return FileResponse(ROOT/'index.html')
@app.get('/style.css')
def css(): return FileResponse(ROOT/'style.css',media_type='text/css')
@app.get('/ui.js')
def script(): return FileResponse(ROOT/'ui.js',media_type='application/javascript')
