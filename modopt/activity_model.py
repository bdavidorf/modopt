"""
activity_model.py — Target-agnostic activity retention predictor.

Since the molecular target is unknown, we use three structural and
physicochemical proxies to estimate the probability that a modification
retains the parent compound's biological activity:

  1. Tanimoto similarity (ECFP4, r=2) to parent
       — conservative modifications score higher
  2. Murcko scaffold conservation
       — modifications that preserve the core scaffold are preferred
  3. Physicochemical profile deviation
       — large drifts in logP, TPSA, MW, HBD, HBA from the parent
         suggest a fundamentally different compound that may not bind similarly

Combined into a single activity_score ∈ [0, 1].

If the user later identifies the target, this module can be replaced with a
ChEMBL-trained classifier without changing any other pipeline code.
"""
from __future__ import annotations
import logging
import math

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

logger = logging.getLogger(__name__)

# Weights for the three components
W_TANIMOTO   = 0.50
W_SCAFFOLD   = 0.30
W_PHYSCHEM   = 0.20

# Gaussian decay sigmas for physicochemical deviation
# (how much change from parent before score starts dropping significantly)
PHYSCHEM_SIGMAS = {
    "logP": 1.5,    # ±1.5 log units → score ~0.7
    "tpsa": 30.0,   # ±30 Å² → score ~0.7
    "mw":   80.0,   # ±80 Da → score ~0.7
    "hbd":  1.5,    # ±1.5 donors → score ~0.7
    "hba":  2.0,    # ±2 acceptors → score ~0.7
}


def initialize_activity_model(parent_mol: Chem.Mol, config: dict) -> dict:
    """
    Build the activity model bundle from the parent compound.
    Must be called once after the parent compound is loaded.

    Returns a bundle dict consumed by predict_activity().
    """
    if parent_mol is None:
        logger.warning("Parent mol is None; activity prediction disabled.")
        return _empty_bundle()

    parent_fp = _morgan_bv(parent_mol)
    parent_scaffold_smi = _scaffold_smiles(parent_mol)
    parent_physchem = _get_physchem(parent_mol)

    logger.info(
        "Activity model: target-agnostic mode. "
        "Scoring modifications by similarity to parent + scaffold conservation + physchem profile."
    )
    logger.info("Parent scaffold: %s", parent_scaffold_smi or "(none)")

    return {
        "parent_fp": parent_fp,
        "parent_scaffold_smi": parent_scaffold_smi,
        "parent_physchem": parent_physchem,
        "mode": "target_agnostic",
    }


def predict_activity(mol: Chem.Mol, bundle: dict) -> dict:
    """
    Predict activity retention score for a single modified molecule.

    Returns
    -------
    {
      activity_score: float  (0-1, higher = more likely to retain activity)
      tanimoto_to_parent: float
      scaffold_preserved: bool
      physchem_deviation_score: float
      confidence: str
    }
    """
    if mol is None or not bundle.get("parent_fp"):
        return _empty_prediction()

    # 1. Tanimoto similarity to parent
    mod_fp = _morgan_bv(mol)
    if mod_fp is None:
        return _empty_prediction()

    tanimoto = DataStructs.TanimotoSimilarity(bundle["parent_fp"], mod_fp)

    # 2. Scaffold conservation
    mod_scaffold_smi = _scaffold_smiles(mol)
    parent_scaffold_smi = bundle.get("parent_scaffold_smi", "")
    scaffold_preserved = _check_scaffold(parent_scaffold_smi, mod_scaffold_smi, mol)
    scaffold_score = 1.0 if scaffold_preserved else _partial_scaffold_score(
        parent_scaffold_smi, mol
    )

    # 3. Physicochemical profile deviation
    parent_physchem = bundle.get("parent_physchem", {})
    mod_physchem = _get_physchem(mol)
    physchem_score = _physchem_deviation_score(parent_physchem, mod_physchem)

    # Combined score
    activity_score = (
        W_TANIMOTO * tanimoto
        + W_SCAFFOLD * scaffold_score
        + W_PHYSCHEM * physchem_score
    )

    # Confidence label based on tanimoto (most interpretable component)
    if tanimoto >= 0.7:
        confidence = "high (conservative modification)"
    elif tanimoto >= 0.45:
        confidence = "medium (moderate structural change)"
    elif tanimoto >= 0.25:
        confidence = "low (significant structural change)"
    else:
        confidence = "very low (radical modification — verify activity experimentally)"

    return {
        "activity_score": round(activity_score, 4),
        "tanimoto_to_parent": round(tanimoto, 4),
        "scaffold_preserved": scaffold_preserved,
        "physchem_deviation_score": round(physchem_score, 4),
        "confidence": confidence,
        # Keep legacy keys so scorer/reporter don't break
        "predicted_active": activity_score >= 0.40,
        "max_tanimoto_to_actives": round(tanimoto, 4),
        "max_tanimoto_to_any": round(tanimoto, 4),
    }


# ── Scaffold helpers ──────────────────────────────────────────────────────────

def _scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold) if scaffold else ""
    except Exception:
        return ""


def _check_scaffold(parent_smi: str, mod_smi: str, mod_mol: Chem.Mol) -> bool:
    """Return True if the parent scaffold is identical to or contained in the modification."""
    if not parent_smi:
        return True   # no scaffold in parent → trivially preserved
    if mod_smi == parent_smi:
        return True
    # Check if parent scaffold is a substructure of modified molecule
    try:
        parent_scaffold_mol = Chem.MolFromSmiles(parent_smi)
        if parent_scaffold_mol and mod_mol.HasSubstructMatch(parent_scaffold_mol):
            return True
    except Exception:
        pass
    return False


def _partial_scaffold_score(parent_smi: str, mod_mol: Chem.Mol) -> float:
    """
    Partial credit when scaffold is not fully preserved.
    Based on Tanimoto between parent scaffold FP and mod scaffold FP.
    """
    if not parent_smi:
        return 1.0
    try:
        parent_sc = Chem.MolFromSmiles(parent_smi)
        mod_sc_smi = _scaffold_smiles(mod_mol)
        if not mod_sc_smi:
            return 0.5
        mod_sc = Chem.MolFromSmiles(mod_sc_smi)
        if parent_sc is None or mod_sc is None:
            return 0.5
        fp1 = _morgan_bv(parent_sc)
        fp2 = _morgan_bv(mod_sc)
        if fp1 and fp2:
            return DataStructs.TanimotoSimilarity(fp1, fp2)
    except Exception:
        pass
    return 0.5


# ── Physicochemical deviation ─────────────────────────────────────────────────

def _get_physchem(mol: Chem.Mol) -> dict:
    try:
        return {
            "logP": Descriptors.MolLogP(mol),
            "tpsa": rdMolDescriptors.CalcTPSA(mol),
            "mw":   Descriptors.MolWt(mol),
            "hbd":  Lipinski.NumHDonors(mol),
            "hba":  Lipinski.NumHAcceptors(mol),
        }
    except Exception:
        return {}


def _physchem_deviation_score(parent: dict, mod: dict) -> float:
    """
    Gaussian decay score for each property deviation.
    Returns geometric mean across all properties.
    """
    if not parent or not mod:
        return 0.5

    scores = []
    for prop, sigma in PHYSCHEM_SIGMAS.items():
        p_val = parent.get(prop)
        m_val = mod.get(prop)
        if p_val is None or m_val is None:
            continue
        deviation = abs(m_val - p_val)
        score = math.exp(-(deviation ** 2) / (2 * sigma ** 2))
        scores.append(score)

    if not scores:
        return 0.5

    # Geometric mean
    product = 1.0
    for s in scores:
        product *= s
    return product ** (1.0 / len(scores))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _morgan_bv(mol: Chem.Mol):
    if mol is None:
        return None
    try:
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    except Exception:
        return None


def _empty_bundle() -> dict:
    return {
        "parent_fp": None,
        "parent_scaffold_smi": "",
        "parent_physchem": {},
        "mode": "disabled",
    }


def _empty_prediction() -> dict:
    return {
        "activity_score": 0.5,
        "tanimoto_to_parent": 0.0,
        "scaffold_preserved": False,
        "physchem_deviation_score": 0.5,
        "confidence": "unavailable",
        "predicted_active": False,
        "max_tanimoto_to_actives": 0.0,
        "max_tanimoto_to_any": 0.0,
    }
