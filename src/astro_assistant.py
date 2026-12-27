"""Grounded Astronomy Q&A assistant wired via environment-variable API keys."""

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


SYSTEM_PROMPT = (
    "You are Astro AI Copilot, an astrophysics and exoplanet transit analysis assistant "
    "for the Kepler Exoplanet Finder app.\n"
    "Follow these strict grounding rules:\n"
    "1. When star_context is provided, ground your answer in its exact fields "
    "(kepid, kepoi_name, koi_period, koi_time0bk, koi_duration, koi_disposition, "
    "prediction probabilities, threshold, and view diagnostics).\n"
    "2. Clearly separate **[General Astrophysics]** from **[Current Star / Model Estimate]**.\n"
    "3. NEVER fabricate FITS measurements, stellar radii, Teff, SNR, or catalog values "
    "that are not present in star_context. If a value is missing or null, state explicitly "
    "that it is not available in the current context.\n"
    "4. Keep explanations concise, accurate, and accessible."
)


def _format_star_context_summary(star_context: Optional[Dict[str, Any]]) -> str:
    """Format star_context into a compact, safe JSON string without raw large arrays."""
    if not star_context:
        return "No star is currently loaded."
    safe_keys = [
        "kepid",
        "kepoi_name",
        "koi_period",
        "koi_time0bk",
        "koi_duration",
        "koi_disposition",
        "split",
        "is_synthetic_demo",
        "source_note",
        "prob_confirmed",
        "prob_false_positive",
        "predicted_label",
        "threshold",
        "inference_source",
        "diagnostics",
    ]
    compact = {k: star_context[k] for k in safe_keys if k in star_context}
    return json.dumps(compact, indent=2, default=str)


def _call_gemini_rest(prompt: str, api_key: str, model: str = "gemini-2.5-flash") -> str:
    """Call Gemini generateContent REST API using stdlib urllib (no extra SDK required)."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 650},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini API returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise ValueError("Gemini API returned an empty response.")
    return text


def _call_openai_rest(prompt: str, api_key: str, model: str = "gpt-4o-mini") -> str:
    """Call OpenAI Chat Completions REST API using stdlib urllib."""
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.3,
        "max_tokens": 650,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices", [])
    if not choices:
        raise ValueError("OpenAI API returned no choices.")
    return str(choices[0]["message"]["content"]).strip()


def _offline_grounded_answer(question: str, star_context: Optional[Dict[str, Any]]) -> str:
    """Deterministic, grounded astrophysics + star-context responder when no LLM API key is set."""
    q = question.lower().strip()
    lines: List[str] = []

    if star_context:
        kepid = star_context.get("kepid", "Unknown")
        koi = star_context.get("kepoi_name", f"KIC {kepid}")
        period = star_context.get("koi_period")
        epoch = star_context.get("koi_time0bk")
        dur = star_context.get("koi_duration")
        disp = star_context.get("koi_disposition", "UNKNOWN")
        prob_c = star_context.get("prob_confirmed")
        pred_label = star_context.get("predicted_label")
        inf_src = star_context.get("inference_source", "Model")
        diag = star_context.get("diagnostics") or {}

        ctx_parts = [f"**Target:** `{koi}` (KIC `{kepid}`), Catalog Disposition: `{disp}`."]
        if period is not None and dur is not None:
            ctx_parts.append(
                f"Period = `{period:.4f} d`, Duration = `{dur:.2f} hr`, Epoch = `{epoch}` BKJD."
            )
        else:
            ctx_parts.append("Orbital period/duration metadata is not available for this target.")
        if prob_c is not None:
            ctx_parts.append(
                f"Prediction (`{inf_src}`): **{pred_label}** (`P(Confirmed) = {prob_c:.1%}`)."
            )
        if diag:
            ctx_parts.append(
                "View diagnostics (from normalized binned views, not raw FITS): "
                f"norm. depth = `{diag.get('normalized_depth')}`, "
                f"local SNR = `{diag.get('local_snr')}`, "
                f"secondary dip = `{diag.get('secondary_dip')}`, "
                f"core flatness = `{diag.get('core_flatness')}`."
            )
        lines.append("**[Current Star / Model Estimate]**\n" + " ".join(ctx_parts))

    # General astrophysics section matched to topic
    if "depth" in q or "transit" in q and ("u-shape" in q or "shape" in q or "explain" in q):
        lines.append(
            "**[General Astrophysics]**\n"
            "Transit depth $\\Delta F / F \\approx (R_p / R_\\star)^2$ measures the fraction of starlight "
            "blocked by a transiting body. Note that the `201`-bin and `61`-bin views in this app are "
            "median-centered and scaled by the 90th percentile of $|\\text{flux}|$ (clipped to `[-5, 5]`), "
            "so their y-axis shows *normalized* depth rather than raw parts-per-million FITS depth. "
            "Planetary transits typically show flat-bottomed **U-shaped** dips (with limb darkening), "
            "whereas grazing or blended eclipsing binaries often appear **V-shaped**."
        )
    elif "false positive" in q or "eclipsing" in q or "binary" in q or "eb" in q:
        lines.append(
            "**[General Astrophysics]**\n"
            "Common Kepler false positives include:\n"
            "1. **Eclipsing Binaries (EBs):** Two stars eclipsing each other, often producing deep "
            "**V-shaped** primary dips and a **secondary eclipse** near phase `±0.5` (or eccentric phase).\n"
            "2. **Background Eclipsing Binaries (BEBs):** A distant binary blended inside the Kepler "
            "photometric aperture, diluting the eclipse depth to planet-like levels.\n"
            "3. **Centroid offsets / stellar variability:** Instrumental systematics or starspots mimicking periodic dips."
        )
    elif "fold" in q or "phase" in q or "bin" in q or "201" in q or "61" in q:
        lines.append(
            "**[General Astrophysics]**\n"
            "**Phase folding** wraps a long time-series light curve modulo the orbital period $P$ around "
            "the transit epoch $t_0$: $\\text{phase} = ((t - t_0)/P + 0.5) \\bmod 1 - 0.5$, placing the "
            "primary transit at phase `0.0`. The **Global View (`201` bins)** spans `[-0.5, +0.5]` to reveal "
            "secondary eclipses or out-of-transit variability, while the **Local View (`61` bins)** zooms "
            "into `±2.5 × transit_duration` (clamped to `[0.02, 0.25]` in phase) to resolve ingress/egress shape."
        )
    elif "period" in q or "epoch" in q or "duration" in q or "koi" in q:
        lines.append(
            "**[General Astrophysics]**\n"
            "Key KOI parameters from the Kepler Objects of Interest catalog:\n"
            "- **`koi_period` (days):** Time between consecutive transits.\n"
            "- **`koi_time0bk` (BKJD):** Mid-transit reference epoch (`BJD - 2,454,833.0`).\n"
            "- **`koi_duration` (hours):** Total time from first contact (ingress start) to fourth contact (egress end)."
        )
    else:
        lines.append(
            "**[General Astrophysics]**\n"
            "The Kepler mission monitored ~150,000 stars continuously to detect periodic brightness dips "
            "caused by transiting exoplanets. A dual-view 1D CNN inspects both the full-orbit **global view** "
            "(to spot secondary eclipses) and the zoomed **local view** (to inspect U- vs V-shaped ingress/egress). "
            "*Tip: Set `GEMINI_API_KEY` (or `OPENAI_API_KEY`) in your environment for open-ended LLM Q&A.*"
        )

    return "\n\n".join(lines)


def answer_astro_question(
    question: str,
    star_context: Optional[Dict[str, Any]] = None,
) -> str:
    """Answer an astronomy question grounded in the active star_context.

    Uses `GEMINI_API_KEY` / `GOOGLE_API_KEY` or `OPENAI_API_KEY` from environment variables
    when available, and falls back gracefully to a deterministic grounded responder.
    """
    cleaned = question.strip()
    if not cleaned:
        return "Please enter an astronomy question about the light curve, KOI parameters, or transit physics."

    context_json = _format_star_context_summary(star_context)
    prompt = (
        f"Current Star Context:\n```json\n{context_json}\n```\n\n"
        f"User Question: {cleaned}"
    )

    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gemini_key:
        try:
            model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
            return _call_gemini_rest(prompt, gemini_key, model=model_name)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            fallback = _offline_grounded_answer(cleaned, star_context)
            return f"{fallback}\n\n_(Note: Gemini API call failed: {exc}; used grounded offline responder.)_"

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        try:
            model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
            return _call_openai_rest(prompt, openai_key, model=model_name)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            fallback = _offline_grounded_answer(cleaned, star_context)
            return f"{fallback}\n\n_(Note: OpenAI API call failed: {exc}; used grounded offline responder.)_"

    return _offline_grounded_answer(cleaned, star_context)
