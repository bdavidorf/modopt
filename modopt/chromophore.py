"""
chromophore.py — Predict skin staining risk from molecular structure.

Algorithm (3 steps):
  1. Named chromophore lookup (Woodward-Fieser empirical rules)
  2. Auxochrome bathochromic corrections
  3. Conjugated path length refinement (BFS on conjugated-bond graph)

λmax is estimated from structural features and mapped to a staining risk
classification and continuous staining score (0 = safe, 1 = severe staining).
"""
from __future__ import annotations
import logging
from collections import deque
from rdkit import Chem
from rdkit.Chem import rdchem

logger = logging.getLogger(__name__)

# ── 1. Named chromophore table ────────────────────────────────────────────────
# (smarts, base_lambda_nm, bathochromic_increment_per_extra_match, name)
CHROMOPHORE_TABLE = [
    # Isolated/extended systems
    ("[#6]=[#6]-[#6]=[#6]",       217, 0,  "diene"),
    ("[#6]=[#6]-[#6]=[O]",        215, 0,  "enone"),
    ("[#6]=[N]-[c]",               280, 0,  "aryl imine"),
    ("[#6]=[N]-[NH]",              300, 0,  "hydrazone"),
    ("[#7]=[#7]",                  330, 0,  "azo"),
    ("[c]-[N]=[N]-[c]",            330, 0,  "diaryl azo"),
    # Aromatic rings
    ("c1ccccc1",                   254, 4,  "benzene"),
    ("c1ccncc1",                   257, 2,  "pyridine"),
    ("c1ccc2ccccc2c1",             311, 5,  "naphthalene"),
    ("c1ccc2cc3ccccc3cc2c1",       375, 8,  "anthracene"),
    ("[c]1[c][c][s]1",             231, 0,  "thiophene"),
    ("[c]1[c][c][o]1",             200, 0,  "furan"),
    ("[c]1[c][c][nH]1",            260, 0,  "pyrrole"),
    ("c1ccc2[nH]ccc2c1",           280, 0,  "indole"),
    # N-heterocyclic fused ring chromophores
    ("c1ccc2nc3ccccc3nc2c1",        362,  0,  "phenazine"),
    ("c1cnc2ccccc2n1",              316,  0,  "quinoxaline"),
    ("c1ccc2nccnc2c1",              316,  0,  "quinoxaline (alt)"),
    ("c1ccc2[nH]cnc2c1",           280,  0,  "benzimidazole"),
    ("[c]1[c][n][c][n]1",          225,  0,  "imidazole"),
    # Carbonyl chromophores
    ("O=[#6]1[#6]=[#6][#6](=O)[#6]=[#6]1",   388, 0, "quinone"),
    ("c1ccc2c(c1)C(=O)c1ccccc1C2=O",         325, 0, "anthraquinone"),
    ("O=C1C=CC(=O)C=C1",                      388, 0, "p-benzoquinone"),
    # Curcuminoid / chalcone / stilbene extended systems
    ("[c]-[CH]=[CH]-[C]=[O]",                    340, 15, "arylidene carbonyl"),
    ("[c]-[CH]=[CH]-[CH]=[CH]-[c]",             330, 12, "stilbene-like"),
    # Full curcuminoid cross-conjugated β-diketone (keto tautomer)
    ("[c]-[CH]=[CH]-[C](=[O])-[CH2]-[C](=[O])-[CH]=[CH]-[c]",
                                                  370,  0, "curcuminoid diketone"),
    # β-keto-enol (enol tautomer — higher λmax)
    ("[c]-[CH]=[CH]-[C](=[O])-[CH]=[C]-[O]",    410,  0, "curcuminoid enol-tautomer"),
    # Chalcone (Ar-CO-CH=CH-Ar)
    ("[c]-[C](=[O])-[CH]=[CH]-[c]",              345,  8, "chalcone"),
]

_CHROMOPHORE_PATTERNS: list[tuple] = []
for smarts, base_lam, inc, cname in CHROMOPHORE_TABLE:
    pat = Chem.MolFromSmarts(smarts)
    if pat is not None:
        _CHROMOPHORE_PATTERNS.append((pat, base_lam, inc, cname, smarts))
    else:
        logger.debug("chromophore.py: could not parse SMARTS %s", smarts)

# ── 2. Auxochrome table ───────────────────────────────────────────────────────
# (smarts, bathochromic_shift_nm, name)
AUXOCHROME_TABLE = [
    ("[NH2]-c",             30,  "primary aromatic amine"),
    ("[OH]-c",               7,  "phenol"),
    ("[#7;H0;X3]-c",        45,  "tertiary aromatic amine"),
    ("[#8;H0;X2]-c",        15,  "aryl ether"),
    ("[SH]-c",              30,  "thiophenol"),
    ("[Br]-c",               5,  "aryl bromide"),
    ("[Cl]-c",               2,  "aryl chloride"),
    ("[F]-c",               -5,  "aryl fluoride (hypsochromic)"),
    ("[N+](=O)[O-]",        50,  "nitro group"),
    ("[c]-C(=O)-[c,#7]",   10,  "aromatic ketone/amide"),
]

_AUXOCHROME_PATTERNS: list[tuple] = []
for smarts, shift, aname in AUXOCHROME_TABLE:
    pat = Chem.MolFromSmarts(smarts)
    if pat is not None:
        _AUXOCHROME_PATTERNS.append((pat, shift, aname))


# ── Public API ────────────────────────────────────────────────────────────────

def analyze_chromophore(mol: Chem.Mol) -> dict:
    """
    Full chromophore analysis.

    Returns
    -------
    {
      lambda_max: int (nm),
      staining_risk: str  ("low" | "low-medium" | "medium" | "high"),
      staining_score: float  (0.0 = no staining, 1.0 = severe),
      chromophores_found: list[str],
      auxochromes_found: list[str],
      max_conjugation_length: int,
    }
    """
    if mol is None:
        return _empty_result()

    # Step 1: Named chromophore lookup
    lambda_max = 200
    chromophores_found: list[str] = []

    for pat, base_lam, inc, cname, _ in _CHROMOPHORE_PATTERNS:
        matches = mol.GetSubstructMatches(pat)
        n_matches = len(matches)
        if n_matches > 0:
            effective = base_lam + (n_matches - 1) * inc
            if effective > lambda_max:
                lambda_max = effective
            chromophores_found.append(f"{cname} (×{n_matches}, λ~{effective}nm)")

    # Step 2: Auxochrome corrections (only when a chromophore is present)
    auxochromes_found: list[str] = []
    total_aux_shift = 0
    if lambda_max > 200:
        for pat, shift, aname in _AUXOCHROME_PATTERNS:
            if mol.HasSubstructMatch(pat):
                total_aux_shift += shift
                auxochromes_found.append(f"{aname} ({'+' if shift >= 0 else ''}{shift}nm)")
        total_aux_shift = max(-30, min(total_aux_shift, 60))  # clamp
        lambda_max += total_aux_shift

    # Step 3: Conjugated path refinement
    conj_path = _longest_conjugated_path(mol)
    path_lambda = 200 + max(0, conj_path - 2) * 22
    if path_lambda > lambda_max:
        lambda_max = path_lambda

    # Classify risk
    risk = _classify_risk(lambda_max)

    # Continuous staining score
    base_scores = {"high": 0.0, "medium": 0.35, "low-medium": 0.70, "low": 1.0}
    base = base_scores[risk]
    # Penalty within each tier based on exact λmax
    if lambda_max > 200:
        penalty = max(0.0, 1.0 - max(0, lambda_max - 270) / 200.0)
        staining_score = base * penalty
    else:
        staining_score = base

    return {
        "lambda_max": int(lambda_max),
        "staining_risk": risk,
        "staining_score": round(staining_score, 4),
        "chromophores_found": chromophores_found,
        "auxochromes_found": auxochromes_found,
        "max_conjugation_length": conj_path,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _classify_risk(lam: float) -> str:
    if lam > 400:   return "high"
    if lam > 330:   return "medium"
    if lam > 270:   return "low-medium"
    return "low"


def _empty_result() -> dict:
    return {
        "lambda_max": 200,
        "staining_risk": "low",
        "staining_score": 1.0,
        "chromophores_found": [],
        "auxochromes_found": [],
        "max_conjugation_length": 0,
    }


def _longest_conjugated_path(mol: Chem.Mol) -> int:
    """
    BFS on the conjugated bond graph to find the longest connected path
    (in number of conjugated bonds).
    """
    conj_atoms: set[int] = set()
    adj: dict[int, list[int]] = {}

    for bond in mol.GetBonds():
        if bond.GetIsConjugated():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            conj_atoms.update([i, j])
            adj.setdefault(i, []).append(j)
            adj.setdefault(j, []).append(i)

    if not conj_atoms:
        return 0

    # For each node, BFS to find the farthest node, then BFS from there
    # (standard "two-BFS" longest path in a graph, approximate for rings)
    def bfs_from(start: int) -> tuple[int, int]:
        """Returns (farthest_node, distance)."""
        visited = {start: 0}
        queue = deque([start])
        farthest, max_d = start, 0
        while queue:
            node = queue.popleft()
            for nb in adj.get(node, []):
                if nb not in visited:
                    visited[nb] = visited[node] + 1
                    if visited[nb] > max_d:
                        max_d = visited[nb]
                        farthest = nb
                    queue.append(nb)
        return farthest, max_d

    max_path = 0
    visited_starts: set[int] = set()

    for start in conj_atoms:
        if start in visited_starts:
            continue
        # Two-BFS: find one end, then measure from it
        end1, _ = bfs_from(start)
        _, dist = bfs_from(end1)
        if dist > max_path:
            max_path = dist
        # Mark connected component as visited (avoid re-BFSing same component)
        # (simple approach: just continue — performance acceptable for drug-sized mols)
        visited_starts.add(start)

    return max_path
