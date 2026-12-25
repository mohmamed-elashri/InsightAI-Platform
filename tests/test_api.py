import unittest
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from app import app
from calibrate import decode, score
from clauses import demo_predict, normalize, refine, topic_scores
from cleaning import clean_text


class TestArabicABSA(unittest.TestCase):
    def test_clean_text_normalizes_arabic(self):
        cleaned = clean_text("الأكلللل تحفةةة جداً!! 😍")
        self.assertIsInstance(cleaned, str)
        self.assertTrue(len(cleaned) > 0)

    def test_clause_refine_mixed_sentiment(self):
        pred, spans = refine("الأكل كان تحفة بس الخدمة بطيئة جدا", {})
        self.assertEqual(pred.get("food"), "positive")
        self.assertEqual(pred.get("service"), "negative")
        self.assertEqual(len(spans), 2)

    def test_clause_refine_negation(self):
        pred, _ = demo_predict("الخدمة مش كويسة خالص", rating=2)
        self.assertEqual(pred.get("service"), "negative")

    def test_topic_scores_fallback_shape(self):
        scores = topic_scores("التوصيل سريع والأكل ممتاز")
        self.assertEqual(scores.shape, (9,))
        self.assertTrue(np.all((scores >= 0.0) & (scores <= 1.0)))

    def test_calibrate_decode_and_score(self):
        a = np.array([[0.9, 0.8, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.02]])
        s = np.zeros((1, 9, 3))
        s[0, 0, 0] = 0.95  # food positive
        s[0, 1, 1] = 0.90  # service negative
        preds = decode(a, s, threshold=0.65, margin=0.15)
        self.assertEqual(preds, [{"food": "positive", "service": "negative"}])
        metrics = score(preds, preds)
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["extra"], 0)


class TestFastAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint_demo_mode(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["mode"], "demo")

    def test_static_and_metadata_endpoints(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/sample").status_code, 200)
        self.assertEqual(self.client.get("/metrics").status_code, 200)
        self.assertEqual(self.client.get("/evaluation").status_code, 200)

    def test_import_and_analyze_sample_csv(self):
        raw = Path("sample.csv").read_bytes()
        imp = self.client.post("/import", content=raw, headers={"Content-Type": "text/csv"})
        self.assertEqual(imp.status_code, 200)
        rows = imp.json()
        self.assertEqual(len(rows), 6)

        res = self.client.post("/analyze", json={"model": "hybrid", "reviews": rows})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("predictions", body)
        self.assertIn("InsightAI Pro", body["predictions"])
        self.assertEqual(len(body["predictions"]["InsightAI Pro"]), 6)
        self.assertEqual(len(body["evidence"]), 6)

    def test_analyze_compare_mode(self):
        res = self.client.post(
            "/analyze",
            json={
                "model": "compare",
                "reviews": [{"text": "الأكل ممتاز بس السعر غالي", "rating": 3}],
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(set(body.keys()), {"InsightAI", "MARBERT", "CAMeLBERT-Mix"})


if __name__ == "__main__":
    unittest.main()
