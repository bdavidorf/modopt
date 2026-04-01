"""
reporter.py — Generate HTML report and CSV/SDF outputs.

HTML report includes:
  - Pipeline header + run metadata
  - Parent compound summary (structure SVG + properties)
  - Summary statistics
  - Interactive property distribution charts (matplotlib → base64 PNG)
  - Top-N compound table with inline SVG structures and colour-coded scores
  - Full results CSV download link (embedded base64)

SVG structures are generated with RDKit MolDraw2DSVG (no PIL required).
"""
from __future__ import annotations
import base64
import csv
import io
import json
import logging
import os
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    logger.warning("matplotlib not available; charts will be skipped.")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem.Draw import rdMolDraw2D
    HAS_RDKIT_DRAW = True
except ImportError:
    HAS_RDKIT_DRAW = False


def generate_report(results: list[dict],
                    base_compound: dict,
                    config: dict,
                    output_dir: str,
                    top_n: int = 50,
                    parent_scores: dict | None = None) -> str:
    """
    Generate HTML report + CSV.  Returns path to HTML file.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Filter and rank
    passing = [r for r in results if r.get("passes_filter", False)]
    all_ranked = sorted(results, key=lambda r: r.get("scores", {}).get("composite", 0), reverse=True)
    top_results = all_ranked[:top_n]

    # CSV
    csv_path = run_dir / "results.csv"
    _write_csv(all_ranked, csv_path)

    # SDF
    sdf_path = run_dir / "top_compounds.sdf"
    _write_sdf(top_results, sdf_path)

    # HTML
    html_path = run_dir / "report.html"
    html = _build_html(
        top_results=top_results,
        all_results=all_ranked,
        base_compound=base_compound,
        config=config,
        timestamp=timestamp,
        passing_count=len(passing),
        csv_path=csv_path,
        parent_scores=parent_scores or {},
    )
    html_path.write_text(html, encoding="utf-8")

    logger.info("Report written to %s", html_path)
    return str(html_path)


# ── HTML builder ──────────────────────────────────────────────────────────────

def _build_html(top_results, all_results, base_compound, config,
                timestamp, passing_count, csv_path, parent_scores=None) -> str:

    compound_id = base_compound.get("compound_id", "Unknown")
    base_smiles = base_compound.get("smiles", "")
    base_props  = base_compound.get("properties", {})
    base_chrom  = base_compound.get("chromophore", {})

    parent_svg = _mol_to_svg(base_smiles, width=300, height=200)
    charts_b64 = _make_charts(all_results) if HAS_MPL else {}
    csv_b64    = _file_to_b64(csv_path)

    rows_html = _build_table_rows(top_results)

    base_lam   = base_chrom.get("lambda_max", "N/A")
    base_logS  = base_props.get("esol_logS", "N/A")
    base_logP  = base_props.get("logP", "N/A")
    base_mw    = base_props.get("mw", "N/A")
    base_risk  = base_chrom.get("staining_risk", "N/A")
    base_tpsa  = base_props.get("tpsa", "N/A")

    score_chart = charts_b64.get("scores", "")
    stain_chart = charts_b64.get("stain", "")
    solub_chart = charts_b64.get("solub", "")

    top_score = top_results[0].get("scores", {}).get("composite", 0) if top_results else 0
    top_mod   = top_results[0].get("description", "N/A") if top_results else "N/A"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ModOpt Report — {compound_id}</title>
<style>
  :root {{
    --bg: #0d1117; --panel: #161b22; --border: #30363d;
    --text: #c9d1d9; --muted: #8b949e; --accent: #58a6ff;
    --green: #3fb950; --yellow: #d29922; --red: #f85149;
    --purple: #bc8cff;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; font-size: 14px; }}
  h1 {{ font-size: 1.8rem; color: var(--accent); }}
  h2 {{ font-size: 1.2rem; color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 6px; margin-bottom: 12px; }}
  h3 {{ font-size: 1rem; color: var(--purple); margin-bottom: 8px; }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 24px; }}
  .header {{ padding: 24px 0 16px; border-bottom: 2px solid var(--border); margin-bottom: 24px; }}
  .meta {{ color: var(--muted); font-size: 0.85rem; margin-top: 6px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; }}
  .stat-val {{ font-size: 2rem; font-weight: bold; color: var(--accent); }}
  .stat-label {{ color: var(--muted); font-size: 0.85rem; }}
  .prop-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }}
  .prop-item {{ background: #0d1117; border-radius: 6px; padding: 8px 12px; }}
  .prop-k {{ color: var(--muted); font-size: 0.78rem; }}
  .prop-v {{ font-weight: bold; color: var(--text); }}
  .parent-flex {{ display: flex; gap: 16px; align-items: flex-start; }}
  .parent-svg {{ flex-shrink: 0; background: white; border-radius: 6px; padding: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th {{ background: #1c2128; color: var(--muted); padding: 8px 10px; text-align: left; position: sticky; top: 0; z-index: 10; }}
  td {{ padding: 6px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }}
  tr:hover td {{ background: #1c2128; }}
  .score-high {{ color: var(--green); font-weight: bold; }}
  .score-mid  {{ color: var(--yellow); font-weight: bold; }}
  .score-low  {{ color: var(--red); font-weight: bold; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }}
  .badge-chrom  {{ background: #21262d; color: #79c0ff; }}
  .badge-solub  {{ background: #21262d; color: #56d364; }}
  .badge-bio    {{ background: #21262d; color: #bc8cff; }}
  .badge-combo  {{ background: #21262d; color: #ffa657; }}
  .risk-high    {{ color: var(--red); }}
  .risk-medium  {{ color: var(--yellow); }}
  .risk-low     {{ color: var(--green); }}
  .chart-img {{ max-width: 100%; border-radius: 6px; }}
  .dl-btn {{ display: inline-block; background: var(--accent); color: #0d1117; padding: 8px 16px; border-radius: 6px; text-decoration: none; font-weight: bold; margin-top: 8px; }}
  .table-wrap {{ overflow-x: auto; }}
  .mol-svg {{ width: 140px; height: 90px; display: block; }}
</style>
</head>
<body>
<div class="container">

  <!-- Header -->
  <div class="header">
    <h1>ModOpt &mdash; Compound Modification Report</h1>
    <p class="meta">Parent compound: <strong>{compound_id}</strong> &nbsp;|&nbsp; Run: {timestamp} &nbsp;|&nbsp; Generated by ModOpt v1.0</p>
    <p class="meta">SMILES: <code>{base_smiles[:120]}{'...' if len(base_smiles) > 120 else ''}</code></p>
  </div>

  <!-- Summary stats -->
  <div class="grid-3">
    <div class="panel">
      <div class="stat-val">{len(all_results)}</div>
      <div class="stat-label">Modifications generated</div>
    </div>
    <div class="panel">
      <div class="stat-val" style="color:var(--green)">{passing_count}</div>
      <div class="stat-label">Pass composite + IP filter</div>
    </div>
    <div class="panel">
      <div class="stat-val" style="color:var(--purple)">{top_score:.3f}</div>
      <div class="stat-label">Top composite score</div>
    </div>
  </div>

  <!-- Parent compound -->
  <div class="panel" style="margin-bottom:24px;">
    <h2>Parent Compound</h2>
    <div class="parent-flex">
      <div class="parent-svg">{parent_svg}</div>
      <div style="flex:1">
        <div class="prop-grid">
          <div class="prop-item"><div class="prop-k">MW</div><div class="prop-v">{base_mw} Da</div></div>
          <div class="prop-item"><div class="prop-k">logP</div><div class="prop-v">{base_logP}</div></div>
          <div class="prop-item"><div class="prop-k">TPSA</div><div class="prop-v">{base_tpsa} Å²</div></div>
          <div class="prop-item"><div class="prop-k">ESOL logS</div><div class="prop-v">{base_logS}</div></div>
          <div class="prop-item"><div class="prop-k">λmax (est.)</div><div class="prop-v">{base_lam} nm</div></div>
          <div class="prop-item"><div class="prop-k">Staining Risk</div><div class="prop-v class-risk-{base_risk}">{base_risk}</div></div>
        </div>
        <p style="margin-top:12px; color:var(--muted); font-size:0.82rem;">
          Problems to address: <strong style="color:var(--red)">skin staining</strong> (λmax {base_lam} nm, {base_risk} risk)
          &nbsp;+&nbsp; <strong style="color:var(--yellow)">low solubility</strong> (logS {base_logS}).
          Goal: reduce λmax below 380 nm and improve logS above &minus;3.
        </p>
      </div>
    </div>
  </div>

  <!-- Charts -->
  {'<div class="grid-3">' if score_chart or stain_chart or solub_chart else ''}
  {f'<div class="panel"><h3>Score Distribution</h3><img class="chart-img" src="data:image/png;base64,{score_chart}" alt="scores"/></div>' if score_chart else ''}
  {f'<div class="panel"><h3>Staining Risk (λmax)</h3><img class="chart-img" src="data:image/png;base64,{stain_chart}" alt="staining"/></div>' if stain_chart else ''}
  {f'<div class="panel"><h3>Solubility (ESOL logS)</h3><img class="chart-img" src="data:image/png;base64,{solub_chart}" alt="solubility"/></div>' if solub_chart else ''}
  {'</div>' if score_chart or stain_chart or solub_chart else ''}

  <!-- Top compounds table -->
  <div class="panel">
    <h2>Top {len(top_results)} Candidate Modifications</h2>
    <p style="color:var(--muted);margin-bottom:12px;font-size:0.82rem;">
      Ranked by composite score. Colour: <span class="score-high">≥0.70 excellent</span> &nbsp;
      <span class="score-mid">0.50–0.70 good</span> &nbsp;
      <span class="score-low">&lt;0.50 marginal</span>
    </p>
    {f'<a class="dl-btn" href="data:text/csv;base64,{csv_b64}" download="modopt_results.csv">⬇ Download Full CSV</a>' if csv_b64 else ''}
    <div class="table-wrap" style="margin-top:12px;">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Structure</th>
            <th>Modification</th>
            <th>Cat.</th>
            <th>Composite</th>
            <th>Staining</th>
            <th>Solubility</th>
            <th>Activity Ret.</th>
            <th>Δ λmax</th>
            <th>Δ logS</th>
            <th>IP</th>
            <th>ADMET</th>
            <th>λmax</th>
            <th>logS</th>
            <th>logP</th>
            <th>MW</th>
            <th>IP Class</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>
  </div>

  <div style="margin-top:24px;color:var(--muted);font-size:0.78rem;border-top:1px solid var(--border);padding-top:12px;">
    ModOpt v1.0 &nbsp;|&nbsp; All predictions are in silico estimates only. Experimental validation required.
    Activity retention scored by structural similarity to parent + scaffold conservation + physicochemical profile deviation (target-agnostic).
    IP novelty assessed via PubChem 2D fingerprint similarity (Tanimoto threshold 80%).
  </div>

</div>
</body>
</html>"""
    return html


def _build_table_rows(results: list[dict]) -> str:
    rows = []
    for i, r in enumerate(results, 1):
        smiles = r.get("smiles", "")
        desc   = r.get("description", "")
        cat    = r.get("category", "")
        sc     = r.get("scores", {})
        props  = r.get("properties", {})
        chrom  = r.get("chromophore", {})
        ip     = r.get("ip", {})

        composite = sc.get("composite", 0)
        score_class = ("score-high" if composite >= 0.70 else
                       "score-mid"  if composite >= 0.50 else "score-low")

        svg = _mol_to_svg(smiles, width=140, height=90) if smiles else ""

        lam = chrom.get("lambda_max", "—")
        risk = chrom.get("staining_risk", "—")
        risk_class = f"risk-{risk}" if risk in ("high", "medium", "low") else ""

        cat_badge_cls = {
            "chromophore": "badge-chrom",
            "solubility":  "badge-solub",
            "bioisostere": "badge-bio",
            "combination": "badge-combo",
        }.get(cat, "badge-bio")

        logS = props.get("esol_logS", "—")
        logP = props.get("logP", "—")
        mw   = props.get("mw", "—")
        ip_class = ip.get("ip_class", "—")

        smiles_trunc = smiles[:60] + "…" if len(smiles) > 60 else smiles

        rows.append(f"""<tr>
          <td>{i}</td>
          <td title="{smiles}">{svg}</td>
          <td style="max-width:220px;word-break:break-word;">{desc}</td>
          <td><span class="badge {cat_badge_cls}">{cat}</span></td>
          <td class="{score_class}">{composite:.3f}</td>
          <td>{sc.get('s_stain', '—'):.3f}</td>
          <td>{sc.get('s_solub', '—'):.3f}</td>
          <td>{sc.get('s_activity', '—'):.3f}</td>
          <td>{sc.get('s_ip', '—'):.3f}</td>
          <td style="color:{'#3fb950' if sc.get('d_lambda',0)>0 else '#f85149' if sc.get('d_lambda',0)<0 else '#8b949e'}">{sc.get('d_lambda', 0):+.1f} nm</td>
          <td style="color:{'#3fb950' if sc.get('d_logS',0)>0 else '#f85149' if sc.get('d_logS',0)<0 else '#8b949e'}">{sc.get('d_logS', 0):+.2f}</td>
          <td>{sc.get('s_admet', '—'):.3f}</td>
          <td class="{risk_class}">{lam} nm</td>
          <td>{logS}</td>
          <td>{logP}</td>
          <td>{mw}</td>
          <td style="font-size:0.75rem;">{ip_class}</td>
        </tr>""")
    return "\n".join(rows)


# ── Molecule rendering ────────────────────────────────────────────────────────

def _mol_to_svg(smiles: str, width: int = 200, height: int = 140) -> str:
    if not HAS_RDKIT_DRAW or not smiles:
        return f'<div style="width:{width}px;height:{height}px;background:#1c2128;border-radius:4px;"></div>'
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        drawer.drawOptions().addStereoAnnotation = False
        drawer.drawOptions().clearBackground = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        # Remove XML declaration for inline embedding
        svg = svg.replace('<?xml version=\'1.0\' encoding=\'utf-8\'?>\n', '')
        return svg
    except Exception as exc:
        logger.debug("SVG generation failed: %s", exc)
        return ""


# ── Charts ────────────────────────────────────────────────────────────────────

def _make_charts(results: list[dict]) -> dict[str, str]:
    """Generate charts and return as base64 PNG strings."""
    charts = {}
    if not HAS_MPL or not results:
        return charts

    composites = [r.get("scores", {}).get("composite", 0) for r in results]
    lambdas    = [r.get("chromophore", {}).get("lambda_max", 200) for r in results]
    logS_vals  = [r.get("properties", {}).get("esol_logS", -5) for r in results]

    dark = "#161b22"
    text_c = "#c9d1d9"
    accent = "#58a6ff"

    # Score distribution
    try:
        fig, ax = plt.subplots(figsize=(4, 3), facecolor=dark)
        ax.set_facecolor(dark)
        ax.hist(composites, bins=20, color=accent, edgecolor="#30363d", alpha=0.9)
        ax.set_xlabel("Composite Score", color=text_c, fontsize=9)
        ax.set_ylabel("Count", color=text_c, fontsize=9)
        ax.tick_params(colors=text_c, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.axvline(0.5, color="#f85149", linestyle="--", linewidth=1, label="Min threshold")
        plt.tight_layout(pad=0.5)
        charts["scores"] = _fig_to_b64(fig)
        plt.close(fig)
    except Exception:
        pass

    # λmax histogram
    try:
        fig, ax = plt.subplots(figsize=(4, 3), facecolor=dark)
        ax.set_facecolor(dark)
        colors = ["#3fb950" if l < 380 else "#d29922" if l < 420 else "#f85149"
                  for l in lambdas]
        ax.hist(lambdas, bins=20, color="#3fb950", edgecolor="#30363d", alpha=0.9)
        ax.axvline(380, color="#f85149", linestyle="--", linewidth=1.2, label="Visible onset")
        ax.set_xlabel("Estimated λmax (nm)", color=text_c, fontsize=9)
        ax.set_ylabel("Count", color=text_c, fontsize=9)
        ax.tick_params(colors=text_c, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        handles = [mpatches.Patch(color="#3fb950", label="< 380 nm (safe)"),
                   mpatches.Patch(color="#f85149", label="≥ 380 nm (risk)")]
        ax.legend(handles=handles, fontsize=7, facecolor=dark, labelcolor=text_c)
        plt.tight_layout(pad=0.5)
        charts["stain"] = _fig_to_b64(fig)
        plt.close(fig)
    except Exception:
        pass

    # ESOL solubility histogram
    try:
        fig, ax = plt.subplots(figsize=(4, 3), facecolor=dark)
        ax.set_facecolor(dark)
        ax.hist(logS_vals, bins=20, color="#bc8cff", edgecolor="#30363d", alpha=0.9)
        ax.axvline(-3, color="#3fb950", linestyle="--", linewidth=1.2, label="Target logS>-3")
        ax.set_xlabel("ESOL logS (log mol/L)", color=text_c, fontsize=9)
        ax.set_ylabel("Count", color=text_c, fontsize=9)
        ax.tick_params(colors=text_c, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.legend(fontsize=7, facecolor=dark, labelcolor=text_c)
        plt.tight_layout(pad=0.5)
        charts["solub"] = _fig_to_b64(fig)
        plt.close(fig)
    except Exception:
        pass

    return charts


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _file_to_b64(path: Path) -> str:
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except Exception:
        return ""


# ── CSV / SDF writers ─────────────────────────────────────────────────────────

def _write_csv(results: list[dict], path: Path):
    if not results:
        return
    fields = [
        "rank", "smiles", "modification_key", "description", "category", "combo",
        "composite", "s_stain", "s_solub", "s_activity", "s_ip", "s_admet",
        "mw", "logP", "tpsa", "hbd", "hba", "esol_logS", "solubility_class",
        "lipinski_pass", "veber_pass", "herg_flag", "ames_flag", "pains_flag",
        "lambda_max", "staining_risk",
        "predicted_active", "activity_score", "max_tanimoto_to_actives",
        "novelty_score", "ip_class", "parent_tanimoto", "passes_filter",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for i, r in enumerate(results, 1):
            row = {
                "rank": i,
                "smiles": r.get("smiles", ""),
                "modification_key": r.get("modification_key", ""),
                "description": r.get("description", ""),
                "category": r.get("category", ""),
                "combo": r.get("combo", False),
                "passes_filter": r.get("passes_filter", False),
            }
            sc = r.get("scores", {})
            for k in ("composite", "s_stain", "s_solub", "s_activity", "s_ip", "s_admet"):
                row[k] = sc.get(k, "")
            p = r.get("properties", {})
            for k in ("mw", "logP", "tpsa", "hbd", "hba", "esol_logS",
                      "solubility_class", "lipinski_pass", "veber_pass",
                      "herg_flag", "ames_flag", "pains_flag"):
                row[k] = p.get(k, "")
            ch = r.get("chromophore", {})
            row["lambda_max"] = ch.get("lambda_max", "")
            row["staining_risk"] = ch.get("staining_risk", "")
            act = r.get("activity", {})
            row["predicted_active"] = act.get("predicted_active", "")
            row["activity_score"] = act.get("activity_score", "")
            row["max_tanimoto_to_actives"] = act.get("max_tanimoto_to_actives", "")
            ip = r.get("ip", {})
            row["novelty_score"] = ip.get("novelty_score", "")
            row["ip_class"] = ip.get("ip_class", "")
            row["parent_tanimoto"] = ip.get("parent_tanimoto", "")
            writer.writerow(row)


def _write_sdf(results: list[dict], path: Path):
    try:
        from rdkit.Chem import SDWriter
        writer = SDWriter(str(path))
        for i, r in enumerate(results, 1):
            mol = Chem.MolFromSmiles(r.get("smiles", ""))
            if mol is None:
                continue
            AllChem.Compute2DCoords(mol)
            sc = r.get("scores", {})
            mol.SetProp("_Name", f"MOD_{i:04d}")
            mol.SetProp("Rank", str(i))
            mol.SetProp("Description", r.get("description", ""))
            mol.SetProp("Category", r.get("category", ""))
            mol.SetProp("Composite_Score", str(sc.get("composite", "")))
            mol.SetProp("Staining_Score", str(sc.get("s_stain", "")))
            mol.SetProp("Solubility_Score", str(sc.get("s_solub", "")))
            mol.SetProp("IP_Score", str(sc.get("s_ip", "")))
            mol.SetProp("Activity_Score", str(sc.get("s_activity", "")))
            mol.SetProp("Lambda_Max", str(r.get("chromophore", {}).get("lambda_max", "")))
            mol.SetProp("IP_Class", str(r.get("ip", {}).get("ip_class", "")))
            writer.write(mol)
        writer.close()
    except Exception as exc:
        logger.warning("SDF write failed: %s", exc)
