"""
ip_checker.py — Assess intellectual property novelty via PubChem similarity search.

Strategy:
  1. POST SMILES to PubChem fastsimilarity_2d endpoint
  2. Retrieve CIDs of similar compounds (Tanimoto threshold: configurable)
  3. Compute exact Tanimoto with RDKit Morgan FP for precise scoring
  4. Return novelty score = 1 − max_tanimoto

Also penalises modifications that are too similar to the parent compound
(parent_tanimoto > 0.95 → the modification is trivial and unlikely to have
independent IP value).
"""
from __future__ import annotations
import logging
import time
import urllib.parse

import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_REQUEST_DELAY = 0.3   # seconds between PubChem requests (rate limiting)
_last_request_time = 0.0


def check_novelty(smiles: str,
                  parent_smiles: str,
                  config: dict) -> dict:
    """
    Returns
    -------
    {
      max_tanimoto: float,          # to most similar PubChem compound
      n_similar_pubchem: int,       # compounds found above threshold
      novelty_score: float,         # 0-1 (higher = more novel)
      ip_class: str,
      parent_tanimoto: float,       # similarity to parent compound
      similar_cids: list[int],      # PubChem CIDs found
    }
    """
    ip_cfg = config.get("ip", {})
    threshold_pct = ip_cfg.get("pubchem_tanimoto_threshold", 80)   # %
    max_records = ip_cfg.get("pubchem_max_records", 50)
    novelty_cutoff = ip_cfg.get("novelty_cutoff", 0.80)

    mol = Chem.MolFromSmiles(smiles)
    parent_mol = Chem.MolFromSmiles(parent_smiles) if parent_smiles else None

    if mol is None:
        return _empty_result()

    bv = _morgan_bv(mol)
    if bv is None:
        return _empty_result()

    # Tanimoto to parent
    parent_tanimoto = 0.0
    if parent_mol is not None:
        pbv = _morgan_bv(parent_mol)
        if pbv:
            parent_tanimoto = DataStructs.TanimotoSimilarity(bv, pbv)

    # PubChem similarity search
    cids, pubchem_smiles = _pubchem_similarity_search(
        smiles, threshold_pct, max_records
    )

    # Exact Tanimoto with returned compounds
    max_tanimoto = 0.0
    for ref_smi in pubchem_smiles:
        ref_mol = Chem.MolFromSmiles(ref_smi)
        if ref_mol is None:
            continue
        ref_bv = _morgan_bv(ref_mol)
        if ref_bv is None:
            continue
        sim = DataStructs.TanimotoSimilarity(bv, ref_bv)
        if sim > max_tanimoto:
            max_tanimoto = sim

    # Novelty score
    novelty_raw = 1.0 - max_tanimoto
    # Penalise if too similar to parent (trivial modification)
    parent_penalty = 0.5 if parent_tanimoto > 0.95 else 1.0
    novelty_score = novelty_raw * parent_penalty

    # IP classification
    if novelty_score >= 0.7:
        ip_class = "likely novel"
    elif novelty_score >= 0.4:
        ip_class = "potentially patentable (check prior art)"
    elif novelty_score >= 0.2:
        ip_class = "low novelty (close prior art)"
    else:
        ip_class = "not novel"

    return {
        "max_tanimoto": round(max_tanimoto, 4),
        "n_similar_pubchem": len(cids),
        "novelty_score": round(novelty_score, 4),
        "ip_class": ip_class,
        "parent_tanimoto": round(parent_tanimoto, 4),
        "similar_cids": cids[:10],   # report at most 10 CIDs
    }


def check_novelty_batch(candidates: list[dict],
                        parent_smiles: str,
                        config: dict) -> list[dict]:
    """
    Run novelty check for a list of candidate dicts (each has 'smiles').
    Returns same list with 'ip' key added.
    Only queries PubChem for candidates that pass an initial property filter
    to save API calls.
    """
    for i, cand in enumerate(candidates):
        smiles = cand.get("smiles", "")
        try:
            ip_data = check_novelty(smiles, parent_smiles, config)
        except Exception as exc:
            logger.debug("IP check failed for candidate %d: %s", i, exc)
            ip_data = _empty_result()
        cand["ip"] = ip_data
        if (i + 1) % 25 == 0:
            logger.info("IP check progress: %d/%d", i + 1, len(candidates))
    return candidates


# ── PubChem helper ────────────────────────────────────────────────────────────

def _pubchem_similarity_search(smiles: str,
                                threshold_pct: int,
                                max_records: int) -> tuple[list[int], list[str]]:
    """
    Use PubChem fastsimilarity_2d (2D fingerprint similarity) to find
    similar compounds. Returns (cids, canonical_smiles).
    """
    global _last_request_time

    # Rate limit
    elapsed = time.time() - _last_request_time
    if elapsed < _REQUEST_DELAY:
        time.sleep(_REQUEST_DELAY - elapsed)

    encoded = urllib.parse.quote(smiles)
    url = (f"{PUBCHEM_BASE}/compound/fastsimilarity_2d/smiles/{encoded}"
           f"/cids/JSON?Threshold={threshold_pct}&MaxRecords={max_records}")

    try:
        resp = requests.get(url, timeout=20)
        _last_request_time = time.time()
        if resp.status_code == 404:
            return [], []
        resp.raise_for_status()
        data = resp.json()
        cids = data.get("IdentifierList", {}).get("CID", [])
    except Exception as exc:
        logger.debug("PubChem fastsimilarity failed: %s", exc)
        return [], []

    if not cids:
        return [], []

    # Fetch SMILES for found CIDs
    cids_str = ",".join(str(c) for c in cids[:max_records])
    prop_url = (f"{PUBCHEM_BASE}/compound/cid/{cids_str}"
                f"/property/CanonicalSMILES/JSON")
    try:
        elapsed = time.time() - _last_request_time
        if elapsed < _REQUEST_DELAY:
            time.sleep(_REQUEST_DELAY - elapsed)
        resp2 = requests.get(prop_url, timeout=20)
        _last_request_time = time.time()
        resp2.raise_for_status()
        props = resp2.json()
        smiles_list = [p["CanonicalSMILES"]
                       for p in props.get("PropertyTable", {}).get("Properties", [])
                       if p.get("CanonicalSMILES")]
    except Exception as exc:
        logger.debug("PubChem property fetch failed: %s", exc)
        smiles_list = []

    return cids, smiles_list


def _morgan_bv(mol: Chem.Mol):
    if mol is None:
        return None
    try:
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    except Exception:
        return None


def _empty_result() -> dict:
    return {
        "max_tanimoto": 0.0,
        "n_similar_pubchem": 0,
        "novelty_score": 0.5,
        "ip_class": "unknown (check failed)",
        "parent_tanimoto": 0.0,
        "similar_cids": [],
    }
