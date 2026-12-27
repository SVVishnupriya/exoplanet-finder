"""Unit tests for phase-folding, inference fallback, grounded AI assistant, and reporting."""

import json
import unittest

import numpy as np
import pandas as pd

from src.astro_assistant import answer_astro_question
from src.inference import (
    compute_threshold_metrics,
    load_model,
    predict_star,
)
from src.phase_folding import (
    GLOBAL_BINS,
    LOCAL_BINS,
    build_demo_star,
    list_cached_stars,
    load_cached_star,
    load_koi_catalog,
    normalize_kepid,
    parse_uploaded_csv,
)
from src.reporting import export_report_json, export_report_markdown


class TestCorePipeline(unittest.TestCase):
    def test_normalize_kepid(self) -> None:
        self.assertEqual(normalize_kepid("KIC 9674564"), 9674564)
        self.assertEqual(normalize_kepid("9674564"), 9674564)
        self.assertEqual(normalize_kepid(9674564), 9674564)
        self.assertIsNone(normalize_kepid("no-digits"))

    def test_demo_stars_and_cache_loading(self) -> None:
        planet = build_demo_star("confirmed")
        eb = build_demo_star("false_positive")
        self.assertEqual(planet["global_view"].shape, (GLOBAL_BINS,))
        self.assertEqual(planet["local_view"].shape, (LOCAL_BINS,))
        self.assertEqual(eb["global_view"].shape, (GLOBAL_BINS,))
        self.assertEqual(eb["local_view"].shape, (LOCAL_BINS,))

        cached_ids = list_cached_stars("data/star_cache")
        if cached_ids:
            catalog = load_koi_catalog("data/splits.csv", "data/koi_sample.csv")
            star = load_cached_star(cached_ids[0], "data/star_cache", catalog)
            self.assertIsNotNone(star)
            assert star is not None
            self.assertEqual(star["global_view"].shape, (GLOBAL_BINS,))
            self.assertEqual(star["local_view"].shape, (LOCAL_BINS,))

    def test_parse_uploaded_csv_time_flux(self) -> None:
        t = np.linspace(100.0, 150.0, 500)
        f = np.ones_like(t)
        df = pd.DataFrame({"time": t, "flux": f})
        parsed = parse_uploaded_csv(df, period=5.0, epoch=102.0, duration_hours=3.0)
        self.assertEqual(parsed["global_view"].shape, (GLOBAL_BINS,))
        self.assertEqual(parsed["local_view"].shape, (LOCAL_BINS,))

    def test_inference_model_and_fallback(self) -> None:
        # Missing checkpoint falls back gracefully
        missing_model, missing_status = load_model("models/nonexistent_model.pt")
        self.assertIsNone(missing_model)
        self.assertFalse(missing_status["loaded"])

        # Trained bootstrap checkpoint loads and scores planet > EB
        trained_model, trained_status = load_model("models/best_model.pt")
        self.assertIsNotNone(trained_model)
        self.assertTrue(trained_status["loaded"])

        planet = build_demo_star("confirmed")
        eb = build_demo_star("false_positive")
        pred_p = predict_star(trained_model, planet["global_view"], planet["local_view"], threshold=0.5)
        pred_eb = predict_star(trained_model, eb["global_view"], eb["local_view"], threshold=0.5)

        self.assertIn("ExoplanetDualCNN", pred_p["inference_source"])
        self.assertGreater(pred_p["prob_confirmed"], pred_eb["prob_confirmed"])
        th_info = compute_threshold_metrics(None, 0.75)
        self.assertFalse(th_info["available"])

    def test_astro_assistant_grounding_and_reporting(self) -> None:
        planet = build_demo_star("confirmed")
        pred = predict_star(None, planet["global_view"], planet["local_view"], threshold=0.5)
        ctx = {**planet, **pred}
        reply = answer_astro_question("Explain this transit depth", ctx)
        self.assertIn("[Current Star / Model Estimate]", reply)
        self.assertIn("[General Astrophysics]", reply)
        self.assertIn("DEMO-PLANET-01", reply)

        qa = [{"role": "user", "content": "Explain this transit depth"}, {"role": "assistant", "content": reply}]
        json_out = export_report_json(planet, pred, qa)
        parsed = json.loads(json_out)
        self.assertEqual(parsed["target"]["kepid"], planet["kepid"])
        self.assertEqual(len(parsed["qa_notes"]), 2)

        md_out = export_report_markdown(planet, pred, qa)
        self.assertIn("# Kepler Exoplanet Finder Report", md_out)
        self.assertIn("Astro AI Copilot Q&A Notes", md_out)


if __name__ == "__main__":
    unittest.main()
