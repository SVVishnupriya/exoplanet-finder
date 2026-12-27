"""Export helpers for generating JSON and Markdown inspection reports."""

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional

import numpy as np


def build_report_payload(
    star_data: Dict[str, Any],
    prediction: Dict[str, Any],
    qa_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Assemble a serializable dictionary summarizing star metadata, views, prediction, and Q&A."""
    g_view = np.asarray(star_data.get("global_view", []), dtype=float)
    l_view = np.asarray(star_data.get("local_view", []), dtype=float)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": {
            "kepid": star_data.get("kepid"),
            "kepoi_name": star_data.get("kepoi_name"),
            "koi_period_days": star_data.get("koi_period"),
            "koi_time0bk": star_data.get("koi_time0bk"),
            "koi_duration_hours": star_data.get("koi_duration"),
            "koi_disposition": star_data.get("koi_disposition"),
            "source_note": star_data.get("source_note"),
        },
        "prediction": {
            "predicted_label": prediction.get("predicted_label"),
            "prob_confirmed": round(float(prediction.get("prob_confirmed", 0.0)), 4),
            "prob_false_positive": round(float(prediction.get("prob_false_positive", 0.0)), 4),
            "threshold": prediction.get("threshold"),
            "inference_source": prediction.get("inference_source"),
            "diagnostics": prediction.get("diagnostics", {}),
        },
        "views_summary": {
            "global_bins": int(len(g_view)),
            "global_min": round(float(np.min(g_view)), 4) if len(g_view) > 0 else None,
            "global_max": round(float(np.max(g_view)), 4) if len(g_view) > 0 else None,
            "local_bins": int(len(l_view)),
            "local_min": round(float(np.min(l_view)), 4) if len(l_view) > 0 else None,
            "local_max": round(float(np.max(l_view)), 4) if len(l_view) > 0 else None,
        },
        "qa_notes": qa_history or [],
    }


def export_report_json(
    star_data: Dict[str, Any],
    prediction: Dict[str, Any],
    qa_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Return a formatted JSON string of the inspection report."""
    payload = build_report_payload(star_data, prediction, qa_history)
    return json.dumps(payload, indent=2, default=str)


def export_report_markdown(
    star_data: Dict[str, Any],
    prediction: Dict[str, Any],
    qa_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Return a clean Markdown summary of the inspection report."""
    payload = build_report_payload(star_data, prediction, qa_history)
    t = payload["target"]
    p = payload["prediction"]
    v = payload["views_summary"]

    lines = [
        f"# Kepler Exoplanet Finder Report — {t['kepoi_name'] or t['kepid']}",
        f"_Generated: {payload['generated_at_utc']}_",
        "",
        "## Target Metadata",
        f"- **KIC ID:** {t['kepid']}",
        f"- **KOI Name:** {t['kepoi_name']}",
        f"- **Catalog Disposition:** {t['koi_disposition']}",
        f"- **Orbital Period (days):** {t['koi_period_days']}",
        f"- **Epoch (BKJD):** {t['koi_time0bk']}",
        f"- **Transit Duration (hours):** {t['koi_duration_hours']}",
        f"- **Data Source:** {t['source_note']}",
        "",
        "## Model Prediction",
        f"- **Predicted Class:** {p['predicted_label']} (threshold = {p['threshold']})",
        f"- **P(Confirmed Planet):** {p['prob_confirmed']:.2%}",
        f"- **P(False Positive):** {p['prob_false_positive']:.2%}",
        f"- **Inference Engine:** {p['inference_source']}",
        "",
        "## Light-Curve Views Summary",
        f"- **Global View:** {v['global_bins']} bins (min={v['global_min']}, max={v['global_max']})",
        f"- **Local View:** {v['local_bins']} bins (min={v['local_min']}, max={v['local_max']})",
        "",
    ]

    if payload["qa_notes"]:
        lines.append("## Astro AI Copilot Q&A Notes")
        for msg in payload["qa_notes"]:
            role = "User" if msg.get("role") == "user" else "Astro AI Copilot"
            lines.append(f"### {role}")
            lines.append(msg.get("content", ""))
            lines.append("")

    return "\n".join(lines)
