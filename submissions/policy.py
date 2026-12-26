"""When an authorized autonomous submission may go out. Everything here can only delay a submission: the
budget, rule, deadline and duplicate gates live in submissions/manager.py and core/compliance.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from core.settings import load_settings
from evaluation.metrics import Metric


def autosubmit_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Global pacing defaults with the competition's `autosubmit:` values on top (null = use the default)."""
    return {**load_settings()["autosubmit"],
            **{k: v for k, v in (config.get("autosubmit") or {}).items() if v is not None}}


def required_gain(config: dict[str, Any], best_submitted: float) -> float:
    """CV gain over the best submitted model worth a submission. A value set for the competition is absolute;
    the global default scales with metrics larger than one (an RMSE of 30,000 is not judged at 0.00001)."""
    own = (config.get("autosubmit") or {}).get("min_improvement")
    if own is not None:
        return float(own)
    if (config.get("external") or {}).get("kind") == "exact":
        return 1e-9 * max(1.0, abs(best_submitted))     # an exact score has no noise: only rounding is ignored
    return float(load_settings()["autosubmit"]["min_improvement"]) * max(1.0, abs(best_submitted))


def worth_submitting(metric: Metric, config: dict[str, Any], cv: float, best_submitted: float | None) -> bool:
    return best_submitted is None or metric.better(cv, best_submitted, required_gain(config, best_submitted))


def pacing_hold(now: datetime, remaining: int, limit: int, last_submission: datetime | None,
                deadline: datetime | None, settings: dict[str, Any]) -> str | None:
    """Reason to wait, or None to go ahead.

    Early in a run the best score improves every few minutes, and submitting each time spent the whole daily
    budget within an hour, leaving nothing for the better models found later. So submissions keep a minimum
    gap, and the last slot(s) stay free until late in the UTC day (Kaggle's budget resets at 00:00 UTC). Both
    relax as time runs out: the gap never exceeds an even spread of the remaining slots over the time left,
    and close to the competition deadline nothing is held back."""
    if remaining <= 0:
        return "daily budget used"
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    window_end = min(midnight, deadline) if deadline else midnight
    minutes_left = max(0.0, (window_end - now).total_seconds() / 60)
    if last_submission is not None:
        gap = min(float(settings["min_gap_minutes"]), minutes_left / (remaining + 1))
        since = (now - last_submission).total_seconds() / 60
        if 0 <= since < gap:
            return f"last submission was {since:.0f} min ago; the gap is {gap:.0f} min"
    final_stretch = deadline is not None and deadline - now <= timedelta(hours=float(settings["final_hours"]))
    reserve = min(int(settings["reserve_late_slots"]), limit - 1)        # a budget of 1 is not held back
    if not final_stretch and now.hour < int(settings["late_hour_utc"]) and remaining <= reserve:
        return f"{remaining} slot(s) kept until {int(settings['late_hour_utc']):02d}:00 UTC"
    return None


def parse_utc(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        out = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return out if out.tzinfo else out.replace(tzinfo=timezone.utc)
