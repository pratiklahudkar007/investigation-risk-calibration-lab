"""Independent fictional investigation risk probabilities and decision policy."""
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression

SCENARIOS = {'stable':0.,'prior_shift':-.9,'segment_shift':0.}
METHODS = ('raw','platt','isotonic')
def cohort(seed,n,scenario='stable'):
    rng=np.random.default_rng(seed)
    segment=rng.integers(0,2,n)
    signal=rng.normal(size=n)
    truth=expit(-2.0+1.3*signal+.65*segment+SCENARIOS[scenario]-
                (1.5*segment if scenario=='segment_shift' else 0))
    y=rng.binomial(1,truth)
    # Same upstream ranking in all cohorts; probability overconfidence.
    raw=expit(2.1*(-.9+1.3*signal+.65*segment))
    return raw, y, segment, truth

def fit_models(seed=40,n=5000):
    r,y,_,_=cohort(seed,n)
    p=LogisticRegression(C=1e4).fit(logit(r).reshape(-1,1),y)
    i=IsotonicRegression(y_min=.00001,y_max=.99999,out_of_bounds='clip').fit(r,y)
    return p,i

def predict(raw,models,method):
    p,i=models
    if method=='raw': return raw
    if method=='platt': return p.predict_proba(logit(raw).reshape(-1,1))[:,1]
    if method=='isotonic': return i.predict(raw)
    raise ValueError('unknown method')

def reliability(p,y):
    band=np.minimum((p*10).astype(int),9)
    rows=[]
    for k in range(10):
        mask=band==k
        if mask.any():
            rows.append(dict(bin=int(k),n=int(mask.sum()),predicted=float(p[mask].mean()),observed=float(y[mask].mean())))
    return rows

def metrics(p,y):
    rows=reliability(p,y)
    return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),
                brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])),
                ece=sum(x['n']*abs(x['predicted']-x['observed']) for x in rows)/len(y),
                observed=float(y.mean()),predicted=float(p.mean()),bins=rows)

def decision(p,y,review_cost,miss_cost,capacity):
    # Review cost is incurred for every reviewed case; a review hypothetically avoids the miss.
    # Capacity is a ceiling, not a mandate to fill the queue.
    eligible=np.flatnonzero(p>=review_cost/miss_cost)
    rank=eligible[np.argsort(-p[eligible],kind='stable')]
    selected=rank[:capacity]
    picked=np.zeros(len(y),bool); picked[selected]=True
    missed=int(y[~picked].sum())
    return dict(reviewed=int(picked.sum()), positives_reviewed=int(y[picked].sum()),
                missed=missed, precision=float(y[picked].mean()) if picked.any() else None,
                recall=float(y[picked].sum()/y.sum()) if y.sum() else None,
                realized_cost=float(review_cost*picked.sum()+miss_cost*missed),
                expected_cost=float(review_cost*picked.sum()+miss_cost*p[~picked].sum()),
                rows=[dict(case=f'CASE-{j+1:05d}',probability=float(p[j]),synthetic_outcome=int(y[j])) for j in selected[:100]])

def evaluate(scenario='stable',review_cost=15.,miss_cost=100.,capacity=1000,seed=94,n=4000,models=None):
    raw,y,seg,truth=cohort(seed,n,scenario); models=models or fit_models()
    results={}
    for name in METHODS+('oracle',):
        p=truth if name=='oracle' else predict(raw,models,name)
        results[name]=dict(overall=metrics(p,y),segments=[dict(segment=f'Group {s+1}',**metrics(p[seg==s],y[seg==s])) for s in (0,1)],
                           decision=decision(p,y,review_cost,miss_cost,capacity))
    return dict(scenario=scenario,n=n,positives=int(y.sum()),threshold=review_cost/miss_cost,capacity=capacity,
                review_cost=review_cost,miss_cost=miss_cost,no_review_cost=float(y.sum()*miss_cost),methods=results)

def benchmark():
    models=fit_models()
    result={}
    for scenario in SCENARIOS:
        base=evaluate(scenario,models=models)
        repetitions=[evaluate(scenario,seed=1200+j,n=2500,capacity=625,models=models) for j in range(24)]
        uncapped=evaluate(scenario,review_cost=30,capacity=4000,models=models)
        for m in uncapped['methods'].values(): m['decision'].pop('rows')
        result[scenario]={'holdout':base,'threshold_stress':uncapped,'repeated':{m:{'mean_brier':float(np.mean([r['methods'][m]['overall']['brier'] for r in repetitions])),
          'mean_ece':float(np.mean([r['methods'][m]['overall']['ece'] for r in repetitions])),
          'mean_cost_per_case':float(np.mean([r['methods'][m]['decision']['realized_cost']/r['n'] for r in repetitions]))}
          for m in METHODS+('oracle',)}}
        for m in result[scenario]['holdout']['methods'].values(): m['decision'].pop('rows')
    return {'calibration_n':5000,'holdout_n':4000,'repeat_n':2500,'repetitions':24,'results':result}

if __name__=='__main__':
    import json
    print(json.dumps(benchmark(),indent=2,allow_nan=False))
