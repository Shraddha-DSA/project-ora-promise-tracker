from __future__ import annotations
import json
from pathlib import Path


def load_pricing(path) -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def cost_per_1000(kind: str, model: str, prompt_tokens: int, completion_tokens: int, n_messages: int, wall_seconds: float,
                  pricing: dict, price_in=None, price_out=None, watts=None, kwh_price=None) -> dict:
    """Returns {'usd_per_1000': float|None, 'basis': str}. None means 'cannot compute honestly: inputs missing'."""
    if n_messages <= 0:
        return {"usd_per_1000": None, "basis": "no messages"}
    if kind == "hosted":
        h = (pricing.get("hosted") or {}).get(model.split(":", 1)[-1], {})
        pin = price_in if price_in is not None else h.get("input_per_mtok")
        pout = price_out if price_out is not None else h.get("output_per_mtok")
        if pin is None or pout is None:
            return {"usd_per_1000": None, "basis": "set --price-in/--price-out (USD per 1M tokens) or config/pricing.json"}
        usd = (prompt_tokens * pin + completion_tokens * pout) / 1e6
        return {"usd_per_1000": usd / n_messages * 1000, "basis": f"{prompt_tokens}+{completion_tokens} tokens at ${pin}/${pout} per 1M"}
    if kind == "local":
        l = pricing.get("local") or {}
        w = watts if watts is not None else l.get("watts_under_load")
        kp = kwh_price if kwh_price is not None else l.get("electricity_usd_per_kwh")
        if w is None or kp is None:
            return {"usd_per_1000": None, "basis": "API $0; set --local-watts and --kwh-price for an electricity estimate"}
        usd = wall_seconds * w / 3.6e6 * kp
        return {"usd_per_1000": usd / n_messages * 1000, "basis": f"electricity only: {w} W x {wall_seconds:.0f}s at ${kp}/kWh"}
    return {"usd_per_1000": 0.0, "basis": "no API / no model"}
