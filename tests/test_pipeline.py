"""COM774 CW2 - automated data and model tests (run by GitHub Actions on every push)."""
import json
import unittest
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sample_v2.csv"
BASELINE = json.loads((ROOT / "baseline_metrics.json").read_text())

REQUIRED_COLUMNS = ["additions", "deletions", "total_churn", "files_modified", "msg_len",
                    "time_since_last_commit", "log_churn", "churn_per_file", "is_failure"]
PII_WORDS = ["email", "author_name", "committer", "login", "message"]


class TestDataQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(DATA)

    def test_required_columns_exist(self):
        for col in REQUIRED_COLUMNS:
            self.assertIn(col, self.df.columns)

    def test_no_missing_values(self):
        self.assertEqual(int(self.df.isnull().sum().sum()), 0)

    def test_target_is_binary(self):
        self.assertTrue(set(self.df["is_failure"].unique()).issubset({0, 1}))

    def test_failure_rate_in_expected_range(self):
        # Full dataset failure rate is about 4.7%; a big shift signals a data problem (drift)
        rate = self.df["is_failure"].mean()
        self.assertTrue(0.01 <= rate <= 0.15, f"failure rate {rate:.3f} outside 1%-15%")

    def test_no_personal_data_columns(self):
        for col in self.df.columns:
            for word in PII_WORDS:
                self.assertNotIn(word, col.lower())


class TestModelRegression(unittest.TestCase):
    """Regression gate: a new model must not fall below the agreed minimum quality."""

    @classmethod
    def setUpClass(cls):
        df = pd.read_csv(DATA)
        X, y = df.drop(columns="is_failure"), df["is_failure"]
        cls.Xtr, cls.Xte, cls.ytr, cls.yte = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42)

    @staticmethod
    def _model():
        return Pipeline([("scaler", StandardScaler()),
                         ("model", LogisticRegression(class_weight="balanced", max_iter=1000))])

    def _score(self, ytrain):
        m = self._model().fit(self.Xtr, ytrain)
        auc = roc_auc_score(self.yte, m.predict_proba(self.Xte)[:, 1])
        rec = recall_score(self.yte, m.predict(self.Xte))
        return auc, rec

    def test_model_meets_quality_gate(self):
        auc, rec = self._score(self.ytr)
        gate = BASELINE["ci_gate"]
        print(f"\nROC-AUC={auc:.3f} (min {gate['min_roc_auc']}), Recall={rec:.3f} (min {gate['min_recall']})")
        self.assertGreaterEqual(auc, gate["min_roc_auc"], "ROC-AUC regression detected")
        self.assertGreaterEqual(rec, gate["min_recall"], "Recall regression detected")

    def test_gate_catches_a_broken_model(self):
        # Negative test: a model trained on shuffled labels must FAIL the gate
        shuffled = self.ytr.sample(frac=1.0, random_state=0).values
        auc, _ = self._score(shuffled)
        self.assertLess(auc, BASELINE["ci_gate"]["min_roc_auc"])


if __name__ == "__main__":
    unittest.main()
