#!/usr/bin/env python3
"""
run_modopt.py — ModOpt Pipeline CLI

Usage
-----
# By SMILES (recommended for known compound):
python run_modopt.py --smiles "O=C(/C=C/c1ccc(O)cc1)CC(=O)/C=C/c1ccc(O)cc1" --name "curcumin"

# By compound name (PubChem lookup):
python run_modopt.py --name "curcumin"

# From SDF file:
python run_modopt.py --sdf compound.sdf

# With custom weights (JSON string):
python run_modopt.py --smiles "..." --weights '{"staining": 0.40, "solubility": 0.25, "activity": 0.20, "ip": 0.10, "admet": 0.05}'

# Force retrain activity model:
python run_modopt.py --smiles "..." --retrain-model

# Quick run (skip IP check, faster):
python run_modopt.py --smiles "..." --skip-ip
"""
from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import yaml

# ── Setup logging ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("modopt")

# ── RDKit availability check ──────────────────────────────────────────────────
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    print("ERROR: RDKit not found. Activate your conda environment:\n"
          "  conda activate modopt\n"
          "  (or: conda activate gammaluc)", file=sys.stderr)
    sys.exit(1)

# ── ModOpt modules ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from modopt.input_parser   import load_compound
from modopt.modifications  import generate_modifications
from modopt.property_predictor import predict_properties
from modopt.chromophore    import analyze_chromophore
from modopt.activity_model import initialize_activity_model, predict_activity
from modopt.ip_checker     import check_novelty
from modopt.scorer         import score_candidate, passes_filter, rank_candidates
from modopt.reporter       import generate_report


def main():
    args = parse_args()
    config = load_config(args.config)

    # Apply CLI weight overrides
    if args.weights:
        try:
            w_override = json.loads(args.weights)
            config.setdefault("scoring", {})["weights"] = {
                **config.get("scoring", {}).get("weights", {}),
                **w_override,
            }
        except json.JSONDecodeError as exc:
            logger.error("Invalid --weights JSON: %s", exc)
            sys.exit(1)

    # Derive weight dict for scorer
    scoring_weights = config.get("scoring", {}).get("weights", {})

    # ── Step 1: Load compound ─────────────────────────────────────────────────
    print_banner("STEP 1: Loading Compound")
    mol, base_smiles, compound_id = load_compound(
        smiles=args.smiles,
        name=args.name,
        sdf_path=args.sdf,
    )
    if args.name and not compound_id:
        compound_id = args.name
    logger.info("Compound loaded: %s | %s", compound_id, base_smiles)

    # Analyse parent compound
    base_props = predict_properties(mol, apply_pains=config.get("admet", {}).get("apply_pains_filter", True))
    base_chrom = analyze_chromophore(mol)
    _print_parent_summary(compound_id, base_smiles, base_props, base_chrom)

    # ── Step 2: Initialise activity model (target-agnostic) ───────────────────
    print_banner("STEP 2: Activity Retention Model")
    model_bundle = initialize_activity_model(mol, config)
    logger.info("Mode: %s", model_bundle.get("mode", "unknown"))

    # ── Step 3: Generate modifications ───────────────────────────────────────
    print_banner("STEP 3: Generating Modifications")
    candidates_raw = generate_modifications(mol, config, base_smiles)
    logger.info("Generated %d unique modifications.", len(candidates_raw))

    # ── Step 4: Predict properties for each modification ─────────────────────
    print_banner("STEP 4: Predicting Properties + Chromophore + Activity")
    admet_cfg = config.get("admet", {})
    apply_pains = admet_cfg.get("apply_pains_filter", True)
    candidates: list[dict] = []

    t0 = time.time()
    for i, cand in enumerate(candidates_raw):
        smi = cand["smiles"]
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue

        # ADMET filter — adaptive: allow up to parent's value + small buffer
        # so compounds like clofazimine (logP 7.49) aren't blanket-excluded
        props = predict_properties(m, apply_pains=apply_pains)
        if props:
            mw   = props.get("mw", 0)
            logP = props.get("logP", 99)
            max_mw   = max(admet_cfg.get("max_mw", 800),
                           base_props.get("mw", 0) + 100)
            max_logP = max(admet_cfg.get("max_logP", 6.0),
                           base_props.get("logP", 6.0) + 0.5)
            if mw > max_mw or mw < admet_cfg.get("min_mw", 100):
                continue
            if logP > max_logP:
                continue

        chrom    = analyze_chromophore(m)
        activity = predict_activity(m, model_bundle)

        cand["properties"]  = props
        cand["chromophore"] = chrom
        cand["activity"]    = activity
        candidates.append(cand)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            logger.info("Progress: %d/%d (%.1fs)", i + 1, len(candidates_raw), elapsed)

    logger.info("After ADMET filter: %d candidates remain.", len(candidates))

    # ── Step 5: IP novelty check ──────────────────────────────────────────────
    if args.skip_ip:
        logger.info("Skipping IP check (--skip-ip).")
        for cand in candidates:
            cand["ip"] = {
                "novelty_score": 0.5,
                "ip_class": "not checked",
                "max_tanimoto": 0.0,
                "parent_tanimoto": 0.0,
                "n_similar_pubchem": 0,
                "similar_cids": [],
            }
    else:
        print_banner("STEP 5: IP Novelty Check (PubChem)")
        logger.info("Checking novelty for %d candidates (this may take a few minutes)...",
                    len(candidates))
        for i, cand in enumerate(candidates):
            try:
                cand["ip"] = check_novelty(cand["smiles"], base_smiles, config)
            except Exception as exc:
                logger.debug("IP check failed for candidate %d: %s", i, exc)
                cand["ip"] = {"novelty_score": 0.5, "ip_class": "check failed",
                              "max_tanimoto": 0.0, "parent_tanimoto": 0.0,
                              "n_similar_pubchem": 0, "similar_cids": []}
            if (i + 1) % 25 == 0:
                logger.info("IP progress: %d/%d", i + 1, len(candidates))

    # ── Step 6: Score and rank ────────────────────────────────────────────────
    print_banner("STEP 6: Scoring & Ranking")

    # Score the parent compound as baseline
    parent_activity = {"activity_score": 1.0}   # parent perfectly retains itself
    parent_ip       = {"novelty_score": 0.0}    # parent is not novel
    parent_scores   = score_candidate(
        props=base_props, chrom=base_chrom,
        activity=parent_activity, ip=parent_ip,
        base_props=base_props, weights=scoring_weights,
    )
    logger.info("Parent baseline composite: %.4f  (stain=%.3f  solub=%.3f)",
                parent_scores["composite"], parent_scores["s_stain"], parent_scores["s_solub"])

    for cand in candidates:
        scores = score_candidate(
            props=cand.get("properties", {}),
            chrom=cand.get("chromophore", {}),
            activity=cand.get("activity", {}),
            ip=cand.get("ip", {}),
            base_props=base_props,
            weights=scoring_weights,
        )
        # Raw deltas on physical values (not clamped scores) for filter logic
        d_logS   = (cand.get("properties", {}).get("esol_logS", -10)
                    - base_props.get("esol_logS", -10))
        d_lambda = (base_chrom.get("lambda_max", 500)
                    - cand.get("chromophore", {}).get("lambda_max", 500))
        scores["d_stain"]     = round(scores["s_stain"]  - parent_scores["s_stain"],  4)
        scores["d_solub"]     = round(scores["s_solub"]  - parent_scores["s_solub"],  4)
        scores["d_composite"] = round(scores["composite"] - parent_scores["composite"], 4)
        scores["d_logS"]      = round(d_logS, 3)
        scores["d_lambda"]    = round(d_lambda, 1)
        cand["scores"] = scores
        cand["passes_filter"] = passes_filter(scores, config, parent_scores,
                                              d_logS=d_logS, d_lambda=d_lambda)

    ranked = rank_candidates(candidates)
    passing = [r for r in ranked if r.get("passes_filter")]
    logger.info("Candidates passing all filters: %d / %d", len(passing), len(ranked))

    # Print top 10 to console
    _print_top_results(ranked[:10])

    # ── Step 7: Generate report ───────────────────────────────────────────────
    print_banner("STEP 7: Generating Report")
    out_dir = args.output_dir or config.get("output", {}).get("results_dir", "output")
    top_n   = config.get("output", {}).get("top_n", 50)

    base_compound_info = {
        "compound_id": compound_id,
        "smiles": base_smiles,
        "properties": base_props,
        "chromophore": base_chrom,
    }

    report_path = generate_report(
        results=ranked,
        base_compound=base_compound_info,
        config=config,
        output_dir=out_dir,
        top_n=top_n,
        parent_scores=parent_scores,
    )

    print(f"\n{'='*60}")
    print(f"  ModOpt complete.")
    print(f"  {len(ranked)} modifications scored.")
    print(f"  {len(passing)} pass IP + composite filter.")
    print(f"  Report: {report_path}")
    print(f"{'='*60}\n")


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="ModOpt — In Silico Compound Modification Optimizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--smiles", help="Input compound as SMILES string")
    src.add_argument("--name",   help="Compound name (PubChem lookup)")
    src.add_argument("--sdf",    help="Path to SDF file")

    p.add_argument("--config",      default="config.yaml", help="Config YAML (default: config.yaml)")
    p.add_argument("--output-dir",  default=None, help="Output directory (overrides config)")
    p.add_argument("--weights",     default=None, help='JSON string: \'{"staining": 0.35, ...}\'')
    p.add_argument("--skip-ip",     action="store_true", help="Skip PubChem IP check (faster)")
    p.add_argument("--verbose",     action="store_true", help="Debug logging")
    return p.parse_args()


def load_config(path: str) -> dict:
    config_path = Path(__file__).parent / path
    if not config_path.exists():
        logger.warning("Config not found at %s; using defaults.", config_path)
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def print_banner(msg: str):
    print(f"\n{'─'*60}")
    print(f"  {msg}")
    print(f"{'─'*60}")


def _print_parent_summary(cid, smiles, props, chrom):
    lam  = chrom.get("lambda_max", "?")
    risk = chrom.get("staining_risk", "?")
    logS = props.get("esol_logS", "?")
    logP = props.get("logP", "?")
    mw   = props.get("mw", "?")
    print(f"\n  Parent: {cid}")
    print(f"  SMILES: {smiles[:70]}{'...' if len(smiles) > 70 else ''}")
    print(f"  MW: {mw} Da  |  logP: {logP}  |  ESOL logS: {logS}")
    print(f"  λmax (est.): {lam} nm  |  Staining risk: {risk}")
    chroms = chrom.get("chromophores_found", [])
    if chroms:
        print(f"  Chromophores: {', '.join(chroms[:3])}")


def _print_top_results(results: list[dict]):
    print(f"\n  {'#':>3}  {'Composite':>10}  {'Stain':>6}  {'Solub':>6}  {'Activ':>6}  {'IP':>6}  Description")
    print(f"  {'─'*80}")
    for i, r in enumerate(results, 1):
        sc = r.get("scores", {})
        print(f"  {i:>3}  {sc.get('composite', 0):>10.4f}  "
              f"{sc.get('s_stain', 0):>6.3f}  "
              f"{sc.get('s_solub', 0):>6.3f}  "
              f"{sc.get('s_activity', 0):>6.3f}  "
              f"{sc.get('s_ip', 0):>6.3f}  "
              f"{r.get('description', '')[:50]}")


if __name__ == "__main__":
    main()
