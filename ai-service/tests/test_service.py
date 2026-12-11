import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

from app.cleanup import sanitize_inputs
from app.features import model_features, normalise_medicine_category
from app.main import app, predictor
from app.model import normalise_prediction, rule_risk


class RuleRiskTests(unittest.TestCase):
    def test_high_risk_when_stock_is_above_two_times_expected_consumption(self) -> None:
        self.assertEqual(rule_risk(100, 10, 10, 30), "HIGH")

    def test_medium_risk_when_stock_is_above_expected_consumption(self) -> None:
        self.assertEqual(rule_risk(15, 10, 10, 30), "MEDIUM")

    def test_low_risk_when_stock_is_within_expected_consumption(self) -> None:
        self.assertEqual(rule_risk(10, 10, 10, 30), "LOW")

    def test_zero_days_with_stock_is_high_risk(self) -> None:
        self.assertEqual(rule_risk(1, 0, 0, 0), "HIGH")

    def test_pending_incoming_stock_can_raise_the_risk(self) -> None:
        self.assertEqual(rule_risk(10, 10, 10, 30, 40), "HIGH")


class PredictionTests(unittest.TestCase):
    def test_numeric_model_outputs_map_to_risk_labels(self) -> None:
        self.assertEqual(normalise_prediction(0), "LOW")
        self.assertEqual(normalise_prediction(np.int64(1)), "MEDIUM")
        self.assertEqual(normalise_prediction(np.int64(2)), "HIGH")
        self.assertIsNone(normalise_prediction(3))


class FeatureTests(unittest.TestCase):
    def test_model_features_support_new_raw_and_derived_features(self) -> None:
        features = model_features(
            [[120, 20, 18, 60, 25.5, 10]],
            [" seasonal "],
            [True],
        )

        self.assertEqual(features.shape, (1, 16))
        self.assertAlmostEqual(float(features[0][11]), 19.4)
        self.assertAlmostEqual(float(features[0][12]), 38.8)
        self.assertAlmostEqual(float(features[0][13]), 120 / (38.8 + 1e-6))
        self.assertAlmostEqual(float(features[0][14]), 2.0)
        self.assertAlmostEqual(float(features[0][15]), 18 / (20 + 1e-6))
        self.assertEqual(features[0][6], 1.0)
        self.assertEqual(list(features[0][7:11]), [0.0, 0.0, 1.0, 0.0])

    def test_model_features_default_missing_categories_to_general(self) -> None:
        features = model_features([[10, 5, 5, 30]])

        self.assertEqual(features.shape, (1, 16))
        self.assertEqual(features[0][6], 0.0)
        self.assertEqual(list(features[0][7:11]), [0.0, 0.0, 0.0, 1.0])

    def test_category_normalisation_handles_case_and_unknown_values(self) -> None:
        self.assertEqual(normalise_medicine_category(" CHRONIC "), "Chronic")
        self.assertEqual(normalise_medicine_category("unknown"), "General")
        self.assertEqual(normalise_medicine_category(""), "General")


class CleanupTests(unittest.TestCase):
    def test_missing_recent_sales_falls_back_to_average_sales(self) -> None:
        cleaned = sanitize_inputs(
            current_stock=10,
            average_monthly_sales=6,
            days_until_expiry=30,
            recent_sales=None,
            medicine_category=" chronic ",
        )

        self.assertEqual(cleaned.recent_sales, 6.0)
        self.assertEqual(cleaned.medicine_category, "Chronic")

    def test_missing_optional_fields_use_safe_defaults(self) -> None:
        cleaned = sanitize_inputs(
            current_stock=10,
            average_monthly_sales=6,
            days_until_expiry=30,
        )

        self.assertEqual(cleaned.unit_price, 0.0)
        self.assertEqual(cleaned.pending_incoming_stock, 0)
        self.assertFalse(cleaned.is_seasonal)
        self.assertEqual(cleaned.medicine_category, "General")

    def test_non_numeric_values_use_safe_defaults(self) -> None:
        cleaned = sanitize_inputs(
            current_stock="bad",
            average_monthly_sales=10,
            days_until_expiry="30",
            recent_sales="N/A",
            unit_price="N/A",
            pending_incoming_stock="N/A",
            is_seasonal=np.bool_(True),
        )

        self.assertEqual(cleaned.current_stock, 0.0)
        self.assertEqual(cleaned.recent_sales, 10.0)
        self.assertEqual(cleaned.unit_price, 0.0)
        self.assertEqual(cleaned.pending_incoming_stock, 0)
        self.assertTrue(cleaned.is_seasonal)

    def test_negative_and_blank_values_are_sanitised(self) -> None:
        cleaned = sanitize_inputs(
            current_stock=-5,
            average_monthly_sales=4,
            days_until_expiry=-3,
            recent_sales="",
            medicine_category="   ",
            pending_incoming_stock=-7,
        )

        self.assertEqual(cleaned.current_stock, 0.0)
        self.assertEqual(cleaned.days_until_expiry, 0.0)
        self.assertEqual(cleaned.recent_sales, 4.0)
        self.assertEqual(cleaned.medicine_category, "General")
        self.assertEqual(cleaned.pending_incoming_stock, 0)


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_predict_contract_uses_fallback_without_model(self) -> None:
        payload = {
            "currentStock": 120,
            "averageMonthlySales": 20,
            "daysUntilExpiry": 60,
            "recentSales": 18,
        }
        with patch.object(predictor, "model", None):
            response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"risk": "HIGH", "fallback_used": True})

    def test_predict_accepts_snake_case_payload(self) -> None:
        payload = {
            "current_stock": 10,
            "average_monthly_sales": 10,
            "days_until_expiry": 30,
            "recent_sales": 10,
        }
        with patch.object(predictor, "model", None):
            response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"risk": "LOW", "fallback_used": True})

    def test_predict_accepts_new_optional_fields(self) -> None:
        payload = {
            "currentStock": 120,
            "averageMonthlySales": 20,
            "daysUntilExpiry": 60,
            "recentSales": 18,
            "medicineCategory": "Seasonal",
            "isSeasonal": True,
            "unitPrice": 12.5,
            "pendingIncomingStock": 10,
        }
        model = Mock()
        model.predict.return_value = np.array(["HIGH"])
        with patch.object(predictor, "model", model):
            response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"risk": "HIGH", "fallback_used": False})
        model.predict.assert_called_once()
        self.assertEqual(model.predict.call_args.args[0].shape, (1, 16))

    def test_negative_stock_is_sanitised_to_low_risk(self) -> None:
        payload = {
            "currentStock": -1,
            "averageMonthlySales": 20,
            "daysUntilExpiry": 60,
            "recentSales": 18,
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"risk": "LOW", "fallback_used": True})

    def test_expired_batch_returns_high_without_calling_model(self) -> None:
        payload = {
            "currentStock": 10,
            "averageMonthlySales": 10,
            "daysUntilExpiry": 0,
            "recentSales": 10,
        }
        model = Mock()
        with patch.object(predictor, "model", model):
            response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"risk": "HIGH", "fallback_used": True})
        model.predict.assert_not_called()

    def test_out_of_stock_returns_low_without_calling_model(self) -> None:
        payload = {
            "currentStock": 0,
            "averageMonthlySales": 10,
            "daysUntilExpiry": 30,
            "recentSales": 10,
        }
        model = Mock()
        with patch.object(predictor, "model", model):
            response = self.client.post("/predict", json=payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"risk": "LOW", "fallback_used": True})
        model.predict.assert_not_called()

    def test_health_reports_model_state(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertIn("model_loaded", response.json())


if __name__ == "__main__":
    unittest.main()
