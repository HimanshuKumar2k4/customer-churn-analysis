import unittest
import pandas as pd
from run import make_churn,churn_analysis
class TestProject(unittest.TestCase):
    def test_churn(self):
       raw=make_churn();metrics,groups,tickets=churn_analysis(raw)
       self.assertEqual(groups.customers.sum(),len(raw));self.assertEqual(tickets.churned.sum(),raw.churn.sum())
       self.assertEqual(metrics["test_size"],600)
       self.assertTrue(.5<=metrics["test_roc_auc"]<=1)
