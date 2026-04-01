# ModOpt — In Silico Compound Modification Optimizer

A robust pipeline for generating, predicting, and ranking chemical modifications of a lead compound. Built specifically for IBD/Th17 biology but universally applicable.

## Scientific Context

The target compound selectively suppresses harmful Th17 cells in autoimmunity while preserving beneficial Th17 responses (C. rodentium clearance in mice). Two translational barriers need to be addressed:
1. **Skin staining** — dark red/orange discoloration (chromophore problem)
2. **Poor solubility** — limits formulation and oral bioavailability

ModOpt systematically explores the chemical modification space and ranks modifications by a weighted composite score, surfacing only candidates with genuine IP potential.

## Pipeline Architecture

```
Input (SMILES / name / SDF)
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│ Step 1: Load & Characterise Parent Compound                   │
│   • ADMET properties (RDKit)                                  │
│   • Chromophore analysis → λmax estimation                    │
└──────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│ Step 2: Activity Model (ChEMBL CHEMBL2093872 / RORγt)        │
│   • Fetch IC50 data, train RandomForest (cached 14 days)     │
│   • Fallback: curated 20-compound reference set              │
└──────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│ Step 3: Modification Engine  (~30 SMARTS reactions)           │
│   • Chromophore disruption (azo reduction, conjugation break) │
│   • Solubility enhancement (OH, COOH, morpholine, etc.)      │
│   • Bioisostere replacements (tetrazole, pyridine, etc.)     │
│   • Sequential combinations (depth-2)                        │
└──────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│ Step 4: Per-Candidate Prediction                              │
│   • ADMET: MW, logP, TPSA, ESOL, Lipinski, Veber, hERG, AMES│
│   • Chromophore: 3-step λmax estimation → staining score     │
│   • Activity: RF P(active) or Tanimoto to RORγt actives      │
└──────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│ Step 5: IP Novelty Check (PubChem fastsimilarity_2d)         │
│   • Tanimoto similarity to known compounds                    │
│   • Novelty score = 1 − max_tanimoto                         │
│   • Parent similarity penalty (trivial mods excluded)        │
└──────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│ Step 6: Composite Scoring                                     │
│   Score = 0.20×ADMET + 0.30×Staining + 0.20×Solubility      │
│         + 0.20×Activity + 0.10×IP                            │
│   Filter: composite ≥ 0.50 AND ip_score ≥ 0.20              │
└──────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│ Step 7: Report Generation                                     │
│   • HTML with inline SVG structures + matplotlib charts       │
│   • Full CSV with all predicted properties                    │
│   • SDF file for top-N candidates                            │
└──────────────────────────────────────────────────────────────┘
```

## Scoring Formula

| Component | Weight | What it rewards |
|-----------|--------|-----------------|
| S_admet | 0.20 | Fewer Lipinski/Veber/hERG/AMES violations |
| **S_stain** | **0.30** | Lower estimated λmax (< 380 nm = safe) |
| S_solubility | 0.20 | Higher ESOL logS (> −3 = soluble) |
| S_activity | 0.20 | Higher P(RORγt active) from RF model |
| S_ip | 0.10 | Lower Tanimoto to any PubChem compound |

Weights are fully configurable via `config.yaml` or `--weights` CLI flag.

## Installation

```bash
# Option A: create new modopt conda environment
conda env create -f environment.yml
conda activate modopt

# Option B: use existing gammaluc environment (has rdkit)
conda activate gammaluc
pip install pyyaml tqdm jinja2
```

## Usage

```bash
# Basic — by compound name
python run_modopt.py --name "curcumin"

# By SMILES (recommended — avoids PubChem name ambiguity)
python run_modopt.py --smiles "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O" --name "curcumin"

# From SDF file
python run_modopt.py --sdf my_compound.sdf

# Fast mode (skip PubChem IP check — much faster, use for exploration)
python run_modopt.py --smiles "..." --skip-ip

# Custom weights (emphasise staining reduction more)
python run_modopt.py --smiles "..." \
  --weights '{"staining": 0.45, "solubility": 0.25, "activity": 0.15, "ip": 0.10, "admet": 0.05}'

# Force retrain activity model (pulls fresh ChEMBL data)
python run_modopt.py --smiles "..." --retrain-model
```

## Output

Each run creates `output/run_YYYYMMDD_HHMMSS/`:
- `report.html` — Interactive HTML report (open in browser)
- `results.csv` — Full ranked results table with all predicted properties
- `top_compounds.sdf` — Top-N modified structures for downstream docking

## Configuration

Edit `config.yaml` to adjust:
- Scoring weights
- ADMET cutoffs (max MW, logP, TPSA)
- IP novelty threshold (default: Tanimoto < 0.80 to any PubChem compound)
- Activity model settings (ChEMBL target ID, IC50 threshold)
- Number of modifications to generate
- Report top-N

## Interpreting Results

### Staining Score
- **1.0** → λmax < 270 nm (safe, no visible absorption)
- **0.70** → λmax 270–330 nm (low-medium risk)
- **0.35** → λmax 330–400 nm (medium risk, near-visible)
- **0.0** → λmax > 400 nm (high risk, visible absorption → skin color)

### IP Score
- **> 0.70** → Likely novel (low similarity to all PubChem compounds)
- **0.40–0.70** → Potentially patentable (check prior art carefully)
- **< 0.20** → Not novel (close structural analogue exists in literature)

### Activity Score
- Trained on ChEMBL RORγt IC50 data (threshold: < 1 µM = active)
- **> 0.70** → High confidence active prediction
- **0.40–0.70** → Moderate confidence
- **< 0.40** → Predicted inactive or uncertain

## Key Modification Strategies

### To reduce skin staining
- `azo_reduce`: N=N → N–N (kills azo chromophore)
- `vinyl_saturate`: Ar–CH=CH–Ar → Ar–CH₂–CH₂–Ar
- `enone_reduce`: α,β-unsat carbonyl → saturated
- `arene_to_pyrimidine`: Blue-shifts absorption toward UV
- `add_cf3_ewg`: CF₃ causes hypsochromic shift

### To improve solubility
- `add_morpholine_aromatic`: pKa ~7, excellent water solubility
- `ArOH_phosphate`: Phosphate prodrug strategy
- `add_cooh_aromatic`: Ionizable at pH 7.4
- `COOH_to_tetrazole`: pKa-matched, better permeability than COOH

### Bioisosteres with IP value
- `phenyl_to_pyridine`: Ring nitrogen, −0.7 logP, common drug scaffold
- `phenyl_to_pyrimidine`: Two ring N, −1.4 logP
- `COOH_to_tetrazole`: Classic patent-differentiating bioisostere

## Notes

- All predictions are **in silico estimates only** — experimental validation is required
- AMES/hERG alerts are structural (SMARTS-based), not quantitative predictions
- The activity model is trained on all RORγt data (full, not isoform-specific)
- PubChem IP search covers ~115M compounds; patent-only databases (SureChEMBL) require separate search
- For IP-sensitive decisions, always consult a patent attorney
