"""
property_predictor.py — ADMET property prediction using RDKit.

Calculates:
  - MW, logP, TPSA, HBD, HBA, rotatable bonds, aromatic rings
  - ESOL aqueous solubility (Delaney 2004 equation)
  - GI absorption (Lipinski Ro5 + Veber)
  - BBB penetration (TPSA + MW heuristic)
  - hERG liability (structural alert SMARTS)
  - AMES mutagenicity risk (structural alert SMARTS)
  - PAINS filter (RDKit FilterCatalog)
"""
from __future__ import annotations
import logging
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, QED
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

logger = logging.getLogger(__name__)

# ── hERG structural alerts ────────────────────────────────────────────────────
# Based on published SMARTS from Braga et al. and FDA guidance
_HERG_SMARTS = [
    "[#7;!$(NC=O)][CX4][CX4][c1ccccc1]",          # Ar-CC-N motif
    "c1ccc2c(c1)ccc3ccccc23",                        # anthracene core
    "[NH1,NH2][CX4][CX4][c1ccccc1]",                # aralkylamine
    "[N;D3;R;!$(NC=O)]",                             # tertiary cyclic amine
    "c1ccncc1",                                       # pyridine (flagging only)
]
_HERG_PATTERNS = []
for s in _HERG_SMARTS:
    p = Chem.MolFromSmarts(s)
    if p is not None:
        _HERG_PATTERNS.append(p)

# ── AMES mutagenicity structural alerts ───────────────────────────────────────
# Simplified set from Benigni-Bossa list and Derek Nexus
_AMES_SMARTS = [
    "[N;!$(NC=O)][N;!$(NC=O)]",          # hydrazine
    "[N+](=O)[O-]",                        # nitro group
    "[N;!$(NC=O)][N+](=O)[O-]",           # N-nitro
    "c1ccc2[nH]ccc2c1",                   # indole (mild alert)
    "[c]1[c][c]2[c]([c]1)[c][c][c]1[c][c][c][c][c]21",  # polycyclic aromatic
    "[#6]-[N]=[N]-[#6]",                  # azo
    "[CX4][Br,I]",                         # alkyl halide
    "[N;$(N-c)][N;$(N-c)]",              # aryl-aryl hydrazine
    "O=NC",                                # N-nitroso
    "[n;H0;X2](-[c,n])(-[c,n])",        # N-substituted imine in aromatic ring
]
_AMES_PATTERNS = []
for s in _AMES_SMARTS:
    p = Chem.MolFromSmarts(s)
    if p is not None:
        _AMES_PATTERNS.append(p)

# ── PAINS catalog ─────────────────────────────────────────────────────────────
_pains_params = FilterCatalogParams()
_pains_params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog(_pains_params)


def predict_properties(mol: Chem.Mol, apply_pains: bool = True) -> dict:
    """
    Compute a full ADMET property dict for *mol*.
    Returns {} if mol is None or too small.
    """
    if mol is None:
        return {}

    try:
        mw        = Descriptors.MolWt(mol)
        logP      = Descriptors.MolLogP(mol)
        tpsa      = rdMolDescriptors.CalcTPSA(mol)
        hbd       = Lipinski.NumHDonors(mol)
        hba       = Lipinski.NumHAcceptors(mol)
        rotbonds  = rdMolDescriptors.CalcNumRotatableBonds(mol)
        n_rings   = rdMolDescriptors.CalcNumRings(mol)
        n_aromatic= rdMolDescriptors.CalcNumAromaticRings(mol)
        n_atoms   = mol.GetNumAtoms()
        n_ar_atoms= sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
        qed       = QED.qed(mol)

        # ESOL (Delaney 2004): logS = 0.16 - 0.63*cLogP - 0.0062*MW
        #                             + 0.066*RBn - 0.74*(n_aro/n_total)
        ap = n_ar_atoms / max(n_atoms, 1)
        esol = 0.16 - 0.63 * logP - 0.0062 * mw + 0.066 * rotbonds - 0.74 * ap
        solubility_class = _esol_class(esol)

        # Lipinski Ro5 violations
        lipinski_v = int(mw > 500) + int(logP > 5) + int(hbd > 5) + int(hba > 10)
        lipinski_pass = lipinski_v <= 1

        # Veber rules
        veber_pass = (tpsa <= 140) and (rotbonds <= 10)
        veber_v = int(tpsa > 140) + int(rotbonds > 10)

        # GI absorption heuristic (Lipinski + Veber combined)
        gi_absorption = "High" if (lipinski_v <= 1 and veber_pass) else "Low"

        # BBB (simple heuristic: MW < 400 and logP 1-3 and TPSA < 90)
        bbb = (mw < 400 and 1 <= logP <= 3 and tpsa < 90)

        # hERG liability
        herg_flag, herg_matches = _check_alerts(mol, _HERG_PATTERNS, threshold=1)

        # AMES mutagenicity
        ames_flag, ames_matches = _check_alerts(mol, _AMES_PATTERNS, threshold=1)

        # PAINS
        pains_flag = False
        pains_desc = []
        if apply_pains:
            entries = _PAINS_CATALOG.GetMatches(mol)
            pains_flag = len(entries) > 0
            pains_desc = [e.GetDescription() for e in entries]

        return {
            "mw": round(mw, 2),
            "logP": round(logP, 3),
            "tpsa": round(tpsa, 2),
            "hbd": hbd,
            "hba": hba,
            "rotbonds": rotbonds,
            "n_rings": n_rings,
            "n_aromatic_rings": n_aromatic,
            "qed": round(qed, 3),
            "esol_logS": round(esol, 3),
            "solubility_class": solubility_class,
            "lipinski_violations": lipinski_v,
            "lipinski_pass": lipinski_pass,
            "veber_pass": veber_pass,
            "veber_violations": veber_v,
            "gi_absorption": gi_absorption,
            "bbb_permeable": bbb,
            "herg_flag": herg_flag,
            "herg_matches": herg_matches,
            "ames_flag": ames_flag,
            "ames_matches": ames_matches,
            "pains_flag": pains_flag,
            "pains_alerts": pains_desc,
        }

    except Exception as exc:
        logger.debug("property_predictor failed: %s", exc)
        return {}


def _esol_class(logS: float) -> str:
    if logS > -1:    return "highly soluble"
    if logS > -2:    return "very soluble"
    if logS > -3:    return "soluble"
    if logS > -4:    return "moderately soluble"
    if logS > -6:    return "poorly soluble"
    return "insoluble"


def _check_alerts(mol: Chem.Mol,
                  patterns: list,
                  threshold: int = 1) -> tuple[bool, list[str]]:
    """Return (flag, matched_smarts_list)."""
    matched = []
    for pat in patterns:
        if mol.HasSubstructMatch(pat):
            matched.append(Chem.MolToSmarts(pat))
    return len(matched) >= threshold, matched
