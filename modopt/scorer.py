"""
scorer.py — Compute a weighted composite score for each modified compound.

Component scores (all 0-1, higher = better):
  S_admet     — ADMET quality (fewer violations)
  S_stain     — Skin staining reduction
  S_solub     — Aqueous solubility
  S_activity  — RORγt / Th17 activity retention
  S_ip        — IP novelty

Composite = Σ w_i × S_i

Compounds failing the minimum IP or composite threshold are flagged but
still included in the output for completeness.
"""
from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = {
    "admet":      0.20,
    "staining":   0.30,
    "solubility": 0.20,
    "activity":   0.20,
    "ip":         0.10,
}


def score_candidate(props: dict,
                    chrom: dict,
                    activity: dict,
                    ip: dict,
                    base_props: dict,
                    weights: dict | None = None) -> dict:
    """
    Compute all component scores and the composite for a single candidate.

    Parameters
    ----------
    props      : output of property_predictor.predict_properties()
    chrom      : output of chromophore.analyze_chromophore()
    activity   : output of activity_model.predict_activity()
    ip         : output of ip_checker.check_novelty()
    base_props : same as props but for the parent compound
    weights    : optional weight overrides (merged with DEFAULT_WEIGHTS)

    Returns
    -------
    {
      s_admet, s_stain, s_solub, s_activity, s_ip,
      composite, passes_filter
    }
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    _normalise_weights(w)

    s_admet    = _score_admet(props)
    s_stain    = _score_staining(chrom, base_props)
    s_solub    = _score_solubility(props, base_props)
    s_activity = _score_activity(activity)
    s_ip       = float(ip.get("novelty_score", 0.5))

    composite = (
        w["admet"]      * s_admet
        + w["staining"] * s_stain
        + w["solubility"] * s_solub
        + w["activity"] * s_activity
        + w["ip"]       * s_ip
    )

    return {
        "s_admet":     round(s_admet, 4),
        "s_stain":     round(s_stain, 4),
        "s_solub":     round(s_solub, 4),
        "s_activity":  round(s_activity, 4),
        "s_ip":        round(s_ip, 4),
        "composite":   round(composite, 4),
    }


def passes_filter(scores: dict, config: dict,
                  parent_scores: dict | None = None,
                  d_logS: float = 0.0,
                  d_lambda: float = 0.0) -> bool:
    """
    Return True if the compound should appear in the main report.

    Two pathways:
    1. Absolute: composite >= threshold AND ip >= threshold
    2. Relative: meaningful raw improvement in logS OR λmax over parent,
       not worse overall, AND minimum IP novelty met.
       (Enables useful output for severely problematic parents like clofazimine
       where absolute thresholds are unreachable in a single modification step.)
    """
    sc_cfg = config.get("scoring", {})
    min_composite = sc_cfg.get("min_composite_score", 0.50)
    min_ip = sc_cfg.get("min_ip_score", 0.20)

    if scores["composite"] >= min_composite and scores["s_ip"] >= min_ip:
        return True

    if parent_scores and scores["s_ip"] >= min_ip:
        composite_gain = scores["composite"] - parent_scores.get("composite", 0)
        # d_logS > 0 means solubility improved; d_lambda > 0 means λmax decreased
        if composite_gain >= 0 and (d_logS >= 0.3 or d_lambda >= 15):
            return True

    return False


def rank_candidates(candidates: list[dict]) -> list[dict]:
    """Sort candidates by composite score descending."""
    return sorted(candidates, key=lambda c: c.get("scores", {}).get("composite", 0),
                  reverse=True)


# ── Component score functions ─────────────────────────────────────────────────

def _score_admet(props: dict) -> float:
    """
    S_admet = max(0, 1 - violations/8)
    Violations: Lipinski (0-4) + Veber (0-2) + hERG×2 + AMES×2
    """
    if not props:
        return 0.5  # unknown

    v = (props.get("lipinski_violations", 0)
         + props.get("veber_violations", 0)
         + 2 * int(props.get("herg_flag", False))
         + 2 * int(props.get("ames_flag", False))
         + 1 * int(props.get("pains_flag", False)))

    return max(0.0, 1.0 - v / 8.0)


def _score_staining(chrom: dict, base_props: dict) -> float:
    """
    Use the pre-computed staining_score from chromophore.analyze_chromophore().
    Score is already in [0, 1] where 1.0 = no staining risk.
    """
    if not chrom:
        return 0.5
    return float(chrom.get("staining_score", 0.5))


def _score_solubility(props: dict, base_props: dict) -> float:
    """
    S_solub based on ESOL logS.
    Maps logS = -6 → 0.0, logS = -2 → 1.0.
    Clamped to [0, 1].
    """
    if not props:
        return 0.5

    logS = props.get("esol_logS", -5.0)
    score = (logS + 6.0) / 4.0
    return max(0.0, min(1.0, score))


def _score_activity(activity: dict) -> float:
    """S_activity = composite retention score (Tanimoto + scaffold + physchem deviation)."""
    if not activity:
        return 0.5
    return float(activity.get("activity_score", 0.5))


# ── Utilities ─────────────────────────────────────────────────────────────────

def _normalise_weights(w: dict):
    """In-place normalise weights to sum to 1.0."""
    total = sum(w.values())
    if abs(total - 1.0) > 0.01:
        logger.warning("Weights do not sum to 1.0 (sum=%.3f); normalising.", total)
        for k in w:
            w[k] /= total
