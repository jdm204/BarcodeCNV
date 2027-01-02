"""Portable, script-free landing page for an inference directory."""

from html import escape
from pathlib import PurePosixPath
from urllib.parse import quote

_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f5f7f9;color:#163045;font:16px/1.55 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:0 4% 4rem}
header{background:#132e43;color:white;padding:2rem 0 .25rem}
header div{max-width:1180px;margin:auto;padding:0 4%}
header b{letter-spacing:.06em;color:#92e9d0}
header b:before{content:"";display:inline-block;width:34px;height:16px;margin-right:9px;
background:repeating-linear-gradient(90deg,currentColor 0 2px,transparent 2px 5px,currentColor 5px 9px,transparent 9px 11px)}
h1{font-size:clamp(2rem,5vw,3rem);letter-spacing:-.04em;margin:.45rem 0 0}
header p{margin:0 0 2rem;color:#d0e0ee}
h2{font-size:1.35rem;margin:0}
a{color:#006963;text-underline-offset:3px;overflow-wrap:anywhere}
a:hover{color:#254bb8}
nav,.row{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;flex-wrap:wrap}
nav{justify-content:flex-start;font-weight:600;margin:1.3rem 0}
section,details{background:white;border:1px solid #dce3ea;border-radius:12px;padding:1.3rem;margin:1rem 0}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,180px),1fr));gap:1rem}
strong{font-size:1.65rem;display:block;font-variant-numeric:tabular-nums}
p,.stats,li{color:#486175}
strong{color:#163045}
.scroll{overflow:auto;max-height:24rem}
table{border-collapse:collapse;width:100%;text-align:left;font-variant-numeric:tabular-nums}
td,th{padding:.55rem;border-bottom:1px solid #e1e9ee}
thead{position:sticky;top:0;background:#edf5f4}
img{display:block;width:100%;margin:1rem auto 0}
.tree{max-height:540px;object-fit:contain}
summary{font-weight:600;cursor:pointer}
li{margin:.4rem 0}
@media(max-width:540px){.stats{grid-template-columns:1fr 1fr;font-size:.88rem}
section,details{padding:1rem}nav{gap:.5rem 1rem}td,th{padding:.4rem;font-size:.85rem}}
@media print{section{break-inside:avoid}.scroll{max-height:none}}
"""

_FIGURES = {
    "tree": "Unrooted clone tree",
    "calls_genome_pooled": "Pooled copy-number calls",
    "signals": "Observed and adjusted signals",
}
_EVIDENCE = {
    "replicated": "Replicated",
    "allele_supported_private": "Singleton with allele support",
    "uncorroborated_private": "Uncorroborated singleton",
}


def _link(path, label=None):
    return f'<a href="{quote(path)}">{escape(label or path)}</a>'


def _membership(groups):
    assigned = groups[groups["group"] > 0]
    rows = []
    for number, members in assigned.groupby("group", sort=True):
        evidence = members["group_evidence"].iloc[0]
        rows.append(
            f'<tr><th scope="row">G{int(number)}</th><td>{len(members):,}</td>'
            f"<td>{int(members['cells'].sum()):,}</td>"
            f"<td>{escape(_EVIDENCE.get(evidence, 'Unclassified'))}</td></tr>"
        )
    if not rows:
        return "<p>No barcodes were assigned to individual clones.</p>"
    return (
        "<p>Primary groups have at least two assigned barcodes or a singleton with allele support. "
        "Replication alone cannot rule out a shared expression programme.</p>"
        '<div class="scroll"><table><thead><tr><th>Group</th><th>Barcodes</th>'
        "<th>Cells</th><th>Evidence</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _figures(files):
    for stem, title in _FIGURES.items():
        png, pdf = (f"plots/{stem}.{ext}" for ext in ("png", "pdf"))
        if png in files:
            links = _link(png, "Full size")
            if pdf in files:
                links += " · " + _link(pdf, "PDF")
            yield (
                f'<section><div class="row"><h2>{title}</h2><span>{links}</span></div>'
                f'<a href="{png}"><img class="{stem}" src="{png}" alt="{title}"></a></section>'
            )


def _downloads(files):
    buckets = {
        "Tables and run details": [],
        "Figures": [],
        "Regional plots": [],
        "Segmentation": [],
        "Python snapshot": [],
    }
    for path in sorted(files - {"index.html"}):
        parts = PurePosixPath(path).parts
        if parts[:2] == ("plots", "regions"):
            category = "Regional plots"
        else:
            category = {
                "plots": "Figures",
                "segmentation": "Segmentation",
                "snapshot": "Python snapshot",
            }.get(parts[0], "Tables and run details")
        buckets[category].append(f"<li>{_link(path)}</li>")
    for name, items in buckets.items():
        if items:
            expanded = " open" if name == "Tables and run details" else ""
            yield f"<details{expanded}><summary>{name} ({len(items)})</summary><ul>{''.join(items)}</ul></details>"


def write_report(path, summary, groups):
    """Render only final assignments and manifest entries. No raw barcode sequences."""
    files = set(summary["files"])
    report = summary["reporting"]
    resolved = summary["metadata"].get("resolved") or {}
    context = ["RNA and alleles" if summary["kind"] == "dual" else "RNA counts"]
    if resolved.get("baseline_ploidy") is not None:
        context.append(f"Baseline ploidy {resolved['baseline_ploidy']}")
    reference = resolved.get("reference_mode_used")
    if reference:
        label = {
            "self_input": "Cohort self-reference",
            "self": "Cohort self-reference",
            "self_fallback": "Cohort self-reference (fallback)",
            "external": "External reference",
        }.get(reference, str(reference))
        context.append(label)
    links = {
        "groups.tsv": "Barcode assignments",
        "clone_states.tsv": "Final clone calls",
        "subclonal_states.tsv": "Varying regions",
        "region_genes.tsv": "Gene overlaps",
        "clone_gene_states.tsv": "Calls by gene",
        "summary.json": "Run details",
    }
    nav = "".join(_link(p, label) for p, label in links.items() if p in files)
    assigned = int((groups["group"] > 0).sum())
    notes = []
    if assigned < len(groups):
        notes.append(
            f"{len(groups) - assigned:,} barcodes have no individual clone assignment (group 0)."
        )
        if "status" in groups:
            notes.append(
                f"{(groups['status'] == 'clade').sum():,} placed at a clade and {(groups['status'] == 'abstained').sum():,} abstained."
            )
    for key, label in (
        ("clone_states", "Final clone calls"),
        ("subclonal_states", "Varying regions"),
        ("plotting", "Figures"),
    ):
        if summary[key]["status"] == "skipped":
            notes.append(
                label
                + " unavailable ("
                + summary[key]["reason"].replace("_", " ")
                + ")."
            )
    note = "<p>" + escape(" ".join(notes)) + "</p>" if notes else ""
    path.write_text(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Clone overview · BarcodeCNV</title><style>{_STYLE}</style></head>
<body><header><div><b>BarcodeCNV</b><h1>Clone overview</h1>
<p>{escape(" · ".join(context))}</p></div></header>
<main><nav>{nav}<a href="#files">All files ↓</a></nav>
<section class="stats" aria-label="Run summary">
<div><strong>{assigned:,} / {len(groups):,}</strong>Barcodes assigned</div>
<div><strong>{report["assigned_groups"]:,}</strong>Groups with assignments</div>
<div><strong>{report["primary_groups"]:,}</strong>Primary groups</div>
<div><strong>{summary["subclonal_states"].get("n_regions", 0):,}</strong>Varying regions reported</div>
</section>
<section><h2>Clone membership</h2>{note}{_membership(groups)}</section>
{"".join(_figures(files))}
<h2 id="files">All files</h2>
{"".join(_downloads(files))}
</main></body></html>
""",
        encoding="utf-8",
    )
