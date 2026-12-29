import unittest
import numpy as np
from fastapi.testclient import TestClient
from calibration import *
from app import app
class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models=fit_models();cls.data=evaluate(models=cls.models)
    def test_seed_reproducible(self):
        for a,b in zip(cohort(2,100),cohort(2,100)): np.testing.assert_array_equal(a,b)
    def test_independent_cohorts(self):
        self.assertFalse(np.array_equal(cohort(40,5000)[0][:4000],cohort(94,4000)[0]))
    def test_stable_platt_brier(self):
        v=self.data['methods'];self.assertLess(v['platt']['overall']['brier'],v['raw']['overall']['brier'])
    def test_platt_rank_unchanged(self):
        v=self.data['methods'];self.assertAlmostEqual(v['platt']['overall']['auc'],v['raw']['overall']['auc'],places=10)
    def test_isotonic_monotonic(self):
        p=predict(np.linspace(.001,.999,100),self.models,'isotonic');self.assertTrue(np.all(np.diff(p)>=0))
    def test_segment_counts(self):
        for m in self.data['methods'].values():
            self.assertEqual(sum(b['n'] for s in m['segments'] for b in s['bins']),4000)
    def test_ece_manual(self):
        self.assertAlmostEqual(metrics(np.array([.1,.3]),np.array([0,1]))['ece'],.4)
    def test_probability_one_bin(self):
        self.assertEqual(reliability(np.array([1.]),np.array([1]))[0]['bin'],9)
    def test_threshold_and_capacity(self):
        v=decision(np.array([.9,.7,.2,.01]),np.array([1,0,1,0]),25,100,1)
        self.assertEqual(v['reviewed'],1);self.assertEqual(v['missed'],1);self.assertEqual(v['realized_cost'],125)
    def test_capacity_not_mandate(self):
        self.assertEqual(decision(np.array([.1,.2]),np.array([0,1]),30,100,2)['reviewed'],0)
    def test_zero_capacity(self):
        d=decision(np.array([.8,.2]),np.array([1,0]),15,100,0)
        self.assertEqual(d['realized_cost'],100);self.assertIsNone(d['precision'])
    def test_cost_threshold_stress(self):
        a=evaluate(review_cost=30,capacity=4000,models=self.models)['methods']
        self.assertLess(a['platt']['decision']['reviewed'],a['raw']['decision']['reviewed'])
    def test_shift_not_retrained(self):
        a=evaluate('prior_shift',models=self.models)['methods']['platt']['overall']
        self.assertGreater(a['ece'],self.data['methods']['platt']['overall']['ece'])
    def test_segment_oracle_rank(self):
        v=evaluate('segment_shift',models=self.models)['methods']
        self.assertGreater(v['oracle']['overall']['auc'],v['platt']['overall']['auc'])
class ApiTests(unittest.TestCase):
    def setUp(self): self.c=TestClient(app)
    def test_api(self):
        r=self.c.get('/api/evaluate?scenario=prior_shift&capacity=10');self.assertEqual(r.status_code,200);self.assertEqual(r.json()['methods']['raw']['decision']['reviewed'],10)
    def test_invalid_scenario(self): self.assertEqual(self.c.get('/api/evaluate?scenario=real').status_code,422)
    def test_invalid_cost(self): self.assertEqual(self.c.get('/api/evaluate?review_cost=100&miss_cost=100').status_code,422)
    def test_bad_capacity(self): self.assertEqual(self.c.get('/api/evaluate?capacity=4001').status_code,422)
    def test_csv(self):
        r=self.c.get('/api/queue.csv?capacity=4');self.assertEqual(r.status_code,200);self.assertEqual(len(r.text.splitlines()),5)
    def test_oracle_not_exported(self): self.assertEqual(self.c.get('/api/queue.csv?method=oracle').status_code,422)
    def test_static(self):
        for path in ('/','/style.css','/ui.js'): self.assertEqual(self.c.get(path).status_code,200)
if __name__=='__main__': unittest.main()
