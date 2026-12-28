"""The numbers behind the Scenarios tab's AI explanation, and the plain text used when the AI's can't be. Holdings are never passed in here:
the only stress results are the reference basket's."""
from __future__ import annotations

import pandas as pd

from . import analogs
from .fed_model import MODEL
from .fed_odds import OUTCOMES
from .fed_view import FUTURES, KALSHI, FedOdds
from .scorecard import UNPROVEN


def _percent(odds) -> dict[str, int]:
    return {k: round(100 * v) for k, v in odds.items()}


def build_facts(macro: dict | None, view: FedOdds | None, model: dict | None, gaps: pd.DataFrame | None, basket: pd.Series | None) -> dict:
    """macro: {"history", "analogs", "scores"}. model: {"decision", "odds", "beats_rules"}. basket: percent change by scenario.
    Anything missing is left out."""
    facts: dict = {}
    if macro is not None and not pd.isna(macro["history"].iloc[-1]["state"]):
        now = macro["history"].iloc[-1]
        facts["macro_state"] = {"state": now["state"], "borderline": bool(now["borderline"]), "stress_flag": "on" if now["stress"] else "off",
                                "growth_score": round(float(now["growth"]), 2), "inflation_score": round(float(now["inflation"]), 2)}
        found = macro["analogs"]
        if found is not None:
            wins = analogs.beats_baselines(macro["scores"]) if not macro["scores"].empty else {}
            facts["state_odds_percent"] = {f"{h} months ahead": _percent(found.odds.loc[h].to_dict()) for h in analogs.HORIZONS}
            facts["state_odds_quality"] = {
                "similar_months_used": len(found.picks), "worth_this_many_equal_months": round(found.effective_sample),
                "close_precedent": not found.no_precedent,
                "beat_simple_rules_in_backtest": {f"{h} months ahead": bool(wins.get(h)) for h in analogs.HORIZONS}}
    decision = model["decision"] if model else next(iter(view.odds), None) if view else None
    if decision is not None:
        sources = {s: _percent({o: odds[o] for o in OUTCOMES}) for s, odds in (view.odds.get(decision, {}) if view else {}).items()
                   if s in (FUTURES, KALSHI)}
        if model:
            sources[MODEL] = _percent(model["odds"])
        if sources:
            facts["next_fed_decision"] = {"date": f"{decision:%b} {decision.day}, {decision.year}", "odds_percent": sources,
                                          "futures_and_kalshi_disagree": view.disagree(decision) if view else False}
        if model:
            facts["next_fed_decision"]["model_beat_every_simple_rule_in_backtest"] = model["beats_rules"]
    if gaps is not None:
        flagged = gaps[gaps["flag"]]
        facts["gaps"] = {"label": UNPROVEN, "flagged": [
            {"outcome": g.outcome, "side": g.side, "model_percent": round(100 * g.model), "kalshi_percent": round(100 * g.market),
             "edge_cents_after_costs": round(100 * g.edge, 1)} for g in flagged.itertuples()]}
    if basket is not None and basket.notna().any():
        facts["reference_basket_percent_change"] = {name: round(v) for name, v in basket.dropna().items()}
    return facts


def fallback_text(facts: dict) -> str:
    """The same reading written by rule."""
    out = []
    state = facts.get("macro_state")
    if state:
        out.append(f"The macro state is {state['state']}{', but it is borderline' if state['borderline'] else ''}, and the stress flag is "
                   f"{state['stress_flag']}.")
    fed = facts.get("next_fed_decision")
    if fed:
        likely = {s: max(odds, key=odds.get) for s, odds in fed["odds_percent"].items()}
        out.append(f"For the {fed['date']} Fed decision, the most likely outcome is " +
                   "; ".join(f"{o} at {fed['odds_percent'][s][o]}% ({s})" for s, o in likely.items()) + ".")
        if fed["futures_and_kalshi_disagree"]:
            out.append("Futures and Kalshi disagree, so treat both with care.")
    gaps = facts.get("gaps")
    if gaps:
        out.append(f"{len(gaps['flagged'])} gap{'s' if len(gaps['flagged']) != 1 else ''} flagged between the model and Kalshi ({gaps['label']})."
                   if gaps["flagged"] else "No gap between the model and Kalshi is big enough to flag.")
    basket = facts.get("reference_basket_percent_change")
    if basket:
        worst = min(basket, key=basket.get)
        out.append(f"The reference basket's worst scenario is {worst}, at {basket[worst]:+d}%.")
    quality = facts.get("state_odds_quality")
    if quality and not quality["close_precedent"]:
        out.append("The biggest uncertainty is that no past month closely resembles today.")
    elif fed and MODEL in fed["odds_percent"]:
        out.append("The biggest uncertainty is the Fed model, which has no proven live record yet.")
    return " ".join(out)
