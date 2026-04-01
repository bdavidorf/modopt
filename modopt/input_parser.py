"""
input_parser.py — Load a compound from SMILES string, PubChem name, or SDF file.
Returns a sanitized RDKit Mol and canonical SMILES.
"""
from __future__ import annotations
import logging
import urllib.parse
import requests
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def load_compound(smiles: str | None = None,
                  name: str | None = None,
                  sdf_path: str | None = None) -> tuple[Chem.Mol, str, str]:
    """
    Load and validate a compound from one of three sources.

    Returns
    -------
    mol : Chem.Mol
    canonical_smiles : str
    compound_id : str   (name, 'input_smiles', or SDF filename stem)
    """
    if smiles:
        return _from_smiles(smiles)
    elif name:
        return _from_pubchem_name(name)
    elif sdf_path:
        return _from_sdf(sdf_path)
    else:
        raise ValueError("Provide --smiles, --name, or --sdf.")


# ── Internal loaders ──────────────────────────────────────────────────────────

def _from_smiles(smiles: str) -> tuple[Chem.Mol, str, str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    AllChem.Compute2DCoords(mol)
    canonical = Chem.MolToSmiles(mol)
    logger.info("Loaded compound from SMILES: %s", canonical)
    return mol, canonical, "input_smiles"


def _from_pubchem_name(name: str) -> tuple[Chem.Mol, str, str]:
    encoded = urllib.parse.quote(name)
    url = f"{PUBCHEM_BASE}/compound/name/{encoded}/property/IsomericSMILES,CanonicalSMILES/JSON"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        props = data["PropertyTable"]["Properties"][0]
        # PubChem may return IsomericSMILES, CanonicalSMILES, or just SMILES
        smiles = (props.get("IsomericSMILES")
                  or props.get("CanonicalSMILES")
                  or props.get("SMILES"))
        if not smiles:
            raise KeyError("No SMILES key found in PubChem response")
    except (requests.RequestException, KeyError, IndexError) as exc:
        raise ValueError(f"PubChem lookup failed for '{name}': {exc}") from exc

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"PubChem returned un-parseable SMILES for '{name}': {smiles}")
    AllChem.Compute2DCoords(mol)
    canonical = Chem.MolToSmiles(mol)
    logger.info("Loaded '%s' from PubChem: %s", name, canonical)
    return mol, canonical, name


def _from_sdf(path: str) -> tuple[Chem.Mol, str, str]:
    suppl = Chem.SDMolSupplier(path, removeHs=True, sanitize=True)
    mol = None
    for m in suppl:
        if m is not None:
            mol = m
            break
    if mol is None:
        raise ValueError(f"No valid molecule found in SDF: {path}")
    AllChem.Compute2DCoords(mol)
    canonical = Chem.MolToSmiles(mol)
    stem = path.rsplit("/", 1)[-1].replace(".sdf", "").replace(".SDF", "")
    logger.info("Loaded compound from SDF '%s': %s", path, canonical)
    return mol, canonical, stem
