"""
modifications.py — Generate systematic chemical modifications of a lead compound.

Strategies:
  1. Chromophore disruption (reduce skin staining)
  2. Solubility enhancement (polar group addition)
  3. Bioisostere replacements
  4. Sequential combinations (depth-2)

All SMARTS reactions are validated with RDKit. Duplicate products are
eliminated by canonical SMILES comparison after sanitization.
"""
from __future__ import annotations
import logging
from itertools import product as itertools_product
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)

# Suppress RDKit unmapped-atom warnings from RunReactants
RDLogger.DisableLog("rdApp.warning")

# ── Reaction catalogue ────────────────────────────────────────────────────────
# Format: { key: (smarts_str, short_description, category) }

REACTIONS: dict[str, tuple[str, str, str]] = {

    # ── 1. Chromophore disruption ─────────────────────────────────────────────
    "azo_reduce": (
        "[c:1][N:2]=[N:3][c:4]>>[c:1][NH:2][NH:3][c:4]",
        "Reduce azo N=N → N–N (eliminates visible chromophore)",
        "chromophore",
    ),
    "azo_to_amide_A": (
        "[c:1][N:2]=[N:3][c:4]>>[c:1][NH:2]C(=O)[c:4]",
        "Replace azo with amide linker (direction A)",
        "chromophore",
    ),
    "azo_to_amide_B": (
        "[c:1][N:2]=[N:3][c:4]>>[c:1]C(=O)[NH:3][c:4]",
        "Replace azo with amide linker (direction B)",
        "chromophore",
    ),
    "azo_to_methylene": (
        "[c:1][N:2]=[N:3][c:4]>>[c:1][CH2][c:4]",
        "Replace azo with methylene bridge (full conjugation break)",
        "chromophore",
    ),
    "vinyl_saturate": (
        "[c:1][CH:2]=[CH:3][c:4]>>[c:1][CH2:2][CH2:3][c:4]",
        "Saturate vinyl bridge between arenes",
        "chromophore",
    ),
    "enone_reduce": (
        "[C:1]=[C:2][C:3](=[O:4])[c,C:5]>>[CH2:1][CH2:2][C:3](=[O:4])[c,C:5]",
        "Reduce α,β-unsaturated carbonyl (breaks conjugated enone)",
        "chromophore",
    ),
    "quinone_reduce": (
        "[c:1][C:2](=[O:3])[c:4]>>[c:1][C:2]([OH:3])[c:4]",
        "Reduce quinone C=O → C–OH (disrupts quinone chromophore)",
        "chromophore",
    ),
    "arene_to_pyrimidine": (
        "[c:1]1[cH:2][c:3][cH:4][c:5][cH:6]1>>[c:1]1[n][c:3][cH:4][c:5][cH:6]1",
        "Introduce ring N (shifts λmax toward UV)",
        "chromophore",
    ),
    "add_ortho_methyl_twist": (
        "[cH:1][c:2]([c:3])[cH:4]>>[c:1]([CH3])[c:2]([c:3])[c:4]",
        "Ortho-methyl steric twist (disrupts coplanarity of π system)",
        "chromophore",
    ),
    "add_cf3_ewg": (
        "[cH:1]>>[c:1]C(F)(F)F",
        "Add CF3 (strong EWG, blue-shifts chromophore)",
        "chromophore",
    ),

    # ── 1b. Phenazine / imine-specific chromophore disruption ────────────────
    "imine_to_amine": (
        "[c:1][N:2]=[C:3]>>[c:1][NH:2][C:3]",
        "Reduce exocyclic imine N=C → N–C (breaks extended phenazine conjugation)",
        "chromophore",
    ),
    "ArCl_to_F": (
        "[c:1][Cl:2]>>[c:1]F",
        "Ar-Cl → Ar-F (bioisostere; slight logP reduction, blocks metabolic site)",
        "chromophore",
    ),

    # ── 2. Solubility enhancement ─────────────────────────────────────────────
    "add_oh_aromatic": (
        "[cH:1]>>[c:1]O",
        "Add –OH to aromatic ring (TPSA +20, logP –0.7)",
        "solubility",
    ),
    "add_cooh_aromatic": (
        "[cH:1]>>[c:1]C(=O)O",
        "Add –COOH to aromatic ring (ionizable, pKa ~4.5)",
        "solubility",
    ),
    "add_nh2_aromatic": (
        "[cH:1]>>[c:1]N",
        "Add –NH2 to aromatic ring (ionizable, pKa ~4.6 conjugate acid)",
        "solubility",
    ),
    "add_morpholine_aromatic": (
        "[cH:1]>>[c:1]N1CCOCC1",
        "Add morpholine substituent (pKa ~7.0, excellent solubility)",
        "solubility",
    ),
    "add_nmepiperazine": (
        "[cH:1]>>[c:1]N1CCN(C)CC1",
        "Add N-methylpiperazine (pKa ~8.5, strong oral bioavailability precedent)",
        "solubility",
    ),
    "add_hydroxyethyl": (
        "[cH:1]>>[c:1]CCO",
        "Add 2-hydroxyethyl chain",
        "solubility",
    ),
    "ArOH_carboxymethyl_ether": (
        "[c:1][OH:2]>>[c:1][O:2]CC(=O)O",
        "ArOH → carboxymethyl ether (ionizable at pH 7.4)",
        "solubility",
    ),
    "ArOH_phosphate": (
        "[c:1][OH:2]>>[c:1][O:2]P(=O)(O)O",
        "ArOH → phosphate monoester (prodrug, large solubility gain)",
        "solubility",
    ),
    "ArOH_hydroxyethyl": (
        "[c:1][OH:2]>>[c:1][O:2]CCO",
        "ArOH → 2-hydroxyethyl ether",
        "solubility",
    ),
    "methyl_to_hydroxymethyl": (
        "[c:1][CH3:2]>>[c:1][CH2:2]O",
        "Ar-CH3 → Ar-CH2OH (modest logP reduction)",
        "solubility",
    ),
    "ArNH2_glycolamide": (
        "[c:1][NH2:2]>>[c:1][NH:2]C(=O)CO",
        "ArNH2 → glycolamide (adds HBD + HBA)",
        "solubility",
    ),
    "add_sulfonamide": (
        "[cH:1]>>[c:1]S(=O)(=O)N",
        "Add sulfonamide (ionizable, TPSA +68)",
        "solubility",
    ),
    "ArCl_to_morpholine": (
        "[c:1][Cl:2]>>[c:1]N1CCOCC1",
        "Ar-Cl → morpholine (replace halogen with ionizable polar group)",
        "solubility",
    ),
    "ArCl_to_piperazine": (
        "[c:1][Cl:2]>>[c:1]N1CCNCC1",
        "Ar-Cl → piperazine (ionizable, pKa ~9, excellent solubility)",
        "solubility",
    ),
    "ArCl_to_NMePiperazine": (
        "[c:1][Cl:2]>>[c:1]N1CCN(C)CC1",
        "Ar-Cl → N-methylpiperazine (ionizable, pKa ~8.5)",
        "solubility",
    ),
    "ArNH_glycolamide": (
        "[c:1][NH:2][c:3]>>[c:1][N:2](C(=O)CO)[c:3]",
        "Ar-NH-Ar → N-glycolamide (adds polar HBD/HBA to secondary amine)",
        "solubility",
    ),
    "add_glucuronide_mimic": (
        "[c:1][OH:2]>>[c:1][O:2]CC(O)C(O)CO",
        "ArOH → polyol chain (mimics glucuronide; very high TPSA)",
        "solubility",
    ),

    # ── 3. Bioisostere replacements ───────────────────────────────────────────
    "COOH_to_tetrazole": (
        "[C:1](=[O])[OH]>>[C:1]1=[N][N][N][NH]1",
        "COOH → tetrazole (pKa-matched bioisostere, better permeability)",
        "bioisostere",
    ),
    "COOH_to_amide": (
        "[C:1](=[O:2])[OH]>>[C:1](=[O:2])N",
        "COOH → primary amide (less ionizable, metabolically stable)",
        "bioisostere",
    ),
    "COOH_to_sulfonamide": (
        "[C:1](=[O:2])[OH]>>[C:1][S](=O)(=O)N",
        "COOH → sulfonamide (weaker acid, better CNS permeability)",
        "bioisostere",
    ),
    "ArOH_to_F": (
        "[c:1][OH:2]>>[c:1]F",
        "ArOH → F (blocks glucuronidation, removes HBD)",
        "bioisostere",
    ),
    "ArOH_to_Cl": (
        "[c:1][OH:2]>>[c:1]Cl",
        "ArOH → Cl (blocks glucuronidation)",
        "bioisostere",
    ),
    "ArNH2_to_ArOH": (
        "[c:1][NH2:2]>>[c:1][OH:2]",
        "ArNH2 → ArOH (removes amine AMES alert, retains H-bond)",
        "bioisostere",
    ),
    "phenyl_to_pyridine": (
        "[c:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1>>[n:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1",
        "Phenyl → pyridine (−0.7 logP, adds H-bond acceptor)",
        "bioisostere",
    ),
    "phenyl_to_pyrimidine": (
        "[c:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1>>[n:1]1[cH:2][n][cH:4][cH:5][cH:6]1",
        "Phenyl → pyrimidine (−1.4 logP, two ring N)",
        "bioisostere",
    ),
    "amide_to_thioamide": (
        "[C:1](=[O:2])[NH:3]>>[C:1](=[S:2])[NH:3]",
        "Amide → thioamide (less susceptible to hydrolysis)",
        "bioisostere",
    ),
    "ester_to_carbamate": (
        "[C:1](=[O:2])[O:3][c,C:4]>>[C:1](=[O:2])[NH][c,C:4]",
        "Ester → carbamate (more hydrolytically stable)",
        "bioisostere",
    ),
    "indane_to_dihydrobenzofuran": (
        "[c:1]1[c:2][CH2:3][CH2:4][c:5]1>>[c:1]1[c:2][CH2:3][O:4][c:5]1",
        "Five-membered ring CH2 → O (oxygen bioisostere)",
        "bioisostere",
    ),
    "add_f_meta": (
        "[cH:1][c:2][cH:3]>>[c:1]([F])[c:2][c:3]",
        "Add meta-F on aromatic ring (metabolic block, mild logP decrease)",
        "bioisostere",
    ),
}

# ── Explicit combination strategies ──────────────────────────────────────────
COMBINATION_STRATEGIES: list[list[str]] = [
    ["ArOH_hydroxyethyl", "phenyl_to_pyridine"],
    ["add_morpholine_aromatic", "azo_to_amide_A"],
    ["COOH_to_tetrazole", "add_nmepiperazine"],
    ["ArOH_phosphate", "ArOH_to_F"],
    ["azo_reduce", "COOH_to_tetrazole"],
    ["add_oh_aromatic", "azo_reduce"],
    ["phenyl_to_pyridine", "add_cooh_aromatic"],
    ["azo_to_amide_A", "add_morpholine_aromatic"],
    ["vinyl_saturate", "add_oh_aromatic"],
    ["enone_reduce", "add_morpholine_aromatic"],
]


# ── Reaction runners ──────────────────────────────────────────────────────────

def _compile_reactions() -> dict[str, object]:
    """Pre-compile all SMARTS reactions. Skip any that fail to parse."""
    compiled: dict[str, object] = {}
    for key, (smarts, desc, cat) in REACTIONS.items():
        rxn = AllChem.ReactionFromSmarts(smarts)
        if rxn is None:
            logger.warning("Could not compile reaction '%s' (SMARTS: %s)", key, smarts)
            continue
        compiled[key] = rxn
    logger.info("Compiled %d / %d reactions", len(compiled), len(REACTIONS))
    return compiled


_COMPILED: dict[str, object] | None = None


def _get_compiled() -> dict[str, object]:
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = _compile_reactions()
    return _COMPILED


def _run_one_reaction(rxn, mol, max_tuples: int = 50) -> list[str]:
    """
    Run a single RDKit reaction and return unique, valid, single-fragment SMILES.
    Handles the common pitfalls:
      - SanitizeMol before MolToSmiles
      - Deduplicate by canonical SMILES
      - Reject multi-fragment products (contains '.')
    """
    unique: dict[str, bool] = {}
    try:
        product_sets = rxn.RunReactants((mol,))
    except Exception as exc:
        logger.debug("RunReactants raised: %s", exc)
        return []

    for prod_set in product_sets[:max_tuples]:
        for prod in prod_set:
            try:
                Chem.SanitizeMol(prod)
                smi = Chem.MolToSmiles(prod)
                if smi and "." not in smi and smi not in unique:
                    unique[smi] = True
            except Exception:
                pass
    return list(unique.keys())


def generate_modifications(mol: Chem.Mol,
                            config: dict,
                            base_smiles: str) -> list[dict]:
    """
    Generate all modifications for *mol*.

    Returns
    -------
    List of dicts:
        smiles, modification_key, description, category, combo
    """
    compiled = _get_compiled()
    max_per_rxn = config.get("modifications", {}).get("max_products_per_reaction", 50)
    max_total = config.get("modifications", {}).get("max_total", 800)
    gen_combos = config.get("modifications", {}).get("generate_combos", True)

    results: list[dict] = []
    seen_smiles: set[str] = {base_smiles}  # exclude parent compound

    # ── Single reactions ──────────────────────────────────────────────────────
    for key, rxn in compiled.items():
        _, desc, cat = REACTIONS[key]
        products = _run_one_reaction(rxn, mol, max_tuples=max_per_rxn)
        for smi in products:
            if smi in seen_smiles:
                continue
            seen_smiles.add(smi)
            results.append({
                "smiles": smi,
                "modification_key": key,
                "description": desc,
                "category": cat,
                "combo": False,
                "combo_steps": [key],
            })
            if len(results) >= max_total:
                logger.info("Hit max_total=%d. Stopping single reactions.", max_total)
                return results

    # ── Combination reactions ─────────────────────────────────────────────────
    if gen_combos and len(results) < max_total:
        _add_combinations(mol, compiled, seen_smiles, results,
                          max_total, max_per_rxn)

    logger.info("Generated %d unique modifications.", len(results))
    return results


def _add_combinations(base_mol: Chem.Mol,
                       compiled: dict,
                       seen_smiles: set[str],
                       results: list[dict],
                       max_total: int,
                       max_per_rxn: int):
    """Apply explicit combination strategies then random 2-reaction pairs."""

    def _apply_sequence(mol_start: Chem.Mol, keys: list[str]) -> list[str]:
        """Apply a sequence of reactions iteratively; return all leaf products."""
        current_smiles: list[str] = [Chem.MolToSmiles(mol_start)]
        for key in keys:
            rxn = compiled.get(key)
            if rxn is None:
                return []
            next_smiles: list[str] = []
            for smi in current_smiles:
                m = Chem.MolFromSmiles(smi)
                if m:
                    next_smiles.extend(_run_one_reaction(rxn, m, max_per_rxn))
            current_smiles = list(set(next_smiles)) if next_smiles else current_smiles
        return current_smiles

    # Explicit combos first
    for combo_keys in COMBINATION_STRATEGIES:
        valid_keys = [k for k in combo_keys if k in compiled]
        if len(valid_keys) < 2:
            continue
        products = _apply_sequence(base_mol, valid_keys)
        _label = "+".join(valid_keys)
        _desc = " → ".join(REACTIONS[k][1] for k in valid_keys if k in REACTIONS)
        for smi in products:
            if smi in seen_smiles:
                continue
            seen_smiles.add(smi)
            results.append({
                "smiles": smi,
                "modification_key": _label,
                "description": _desc,
                "category": "combination",
                "combo": True,
                "combo_steps": valid_keys,
            })
            if len(results) >= max_total:
                return

    # Auto-generate cross-category pairs (chromophore × solubility, etc.)
    chrom_keys = [k for k in compiled if REACTIONS[k][2] == "chromophore"]
    solub_keys  = [k for k in compiled if REACTIONS[k][2] == "solubility"]
    bio_keys    = [k for k in compiled if REACTIONS[k][2] == "bioisostere"]

    auto_pairs = (
        list(itertools_product(chrom_keys[:4], solub_keys[:4]))
        + list(itertools_product(chrom_keys[:3], bio_keys[:3]))
        + list(itertools_product(solub_keys[:3], bio_keys[:3]))
    )

    for k1, k2 in auto_pairs:
        if len(results) >= max_total:
            return
        products = _apply_sequence(base_mol, [k1, k2])
        _label = f"{k1}+{k2}"
        _desc = f"{REACTIONS[k1][1]} → {REACTIONS[k2][1]}"
        for smi in products:
            if smi in seen_smiles:
                continue
            seen_smiles.add(smi)
            results.append({
                "smiles": smi,
                "modification_key": _label,
                "description": _desc,
                "category": "combination",
                "combo": True,
                "combo_steps": [k1, k2],
            })
            if len(results) >= max_total:
                return
