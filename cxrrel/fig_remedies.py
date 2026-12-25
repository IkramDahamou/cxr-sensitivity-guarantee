"""Main figures of the remedies analysis (SAP v1.1 A.6, criterion D).

Figure A (plot_sensitivity_by_k): external sensitivity against k.
Figure B (plot_false_alerts_by_k): false alerts per 1000 patients against k for
R2, R6 and the oracle -- the PRICE of the sensitivity guarantee.


External sensitivity (seed mean of the per-seed mean, band = seed mean of the
per-seed 2.5-97.5% repetition interval) against the number k of local
positives, for R0, R1, R2, R6 and the oracle, one panel per external site.
Points where a strategy is "not applicable" (fallback in > 50% of repetitions,
e.g. R6 at k < 11) are not drawn: the strategy then equals R0.

Colours: the first five slots of the validated default categorical palette,
always in this order, with a distinct marker and line style per strategy so
that the figure stays readable in greyscale and for colour-blind readers.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, MUTED = "#191919", "#666666"
STRATEGIES = [  # key template, label, colour, marker, line style
    ("R0", "R0 internal threshold", "#257de0", "o", "-"),
    ("R1", "R1 local T + q", "#f47230", "s", "--"),
    ("R2@{t}", "R2 local threshold", "#00b894", "^", "-"),
    ("R6@{t}", "R6 local threshold with guarantee", "#f2a600", "D", "-."),
    ("oracle@{t}", "Oracle (whole site)", "#ee7fac", "v", ":"),
]
SITE_LABELS = {"external_chexpert": "CheXpert (report-derived labels)",
               "external_vindr": "VinDr-CXR (radiologist labels)",
               "external_padchest": "PadChest"}
SITE_ORDER = list(SITE_LABELS)          # CheXpert first, as in the paper


def _ordered_sites(remedies):
    sites = [s for s in remedies if remedies[s].get("by_k")]
    return sorted(sites, key=lambda s: (SITE_ORDER.index(s) if s in SITE_ORDER else len(SITE_ORDER), s))


def _leaf(node, *path):
    for p in path:
        if not isinstance(node, dict) or p not in node:
            return None
        node = node[p]
    if isinstance(node, dict) and "mean" in node and not isinstance(node["mean"], dict):
        return node["mean"]            # aggregate over seeds -> seed mean
    return node


def series(remedies_site: dict, key: str, metric: str = "sensitivity") -> dict:
    """k -> (mean, p025, p975) of `metric` for one strategy; not-applicable points dropped."""
    by_k = remedies_site.get("by_k", {})
    out = {}
    for k in sorted((k for k in by_k if k.isdigit()), key=int):
        node = by_k[k].get(key)
        if node is None or (_leaf(node, "not_applicable") or 0) > 0.5:
            continue
        m = _leaf(node, "all", metric, "mean")
        lo = _leaf(node, "all", metric, "p025")
        hi = _leaf(node, "all", metric, "p975")
        if m is not None:
            out[int(k)] = (m, lo, hi)
    return out


def plot_sensitivity_by_k(remedies: dict, out_path, target: str = "0.80",
                          floor: float = 0.75, watermark: str | None = None):
    """remedies: {site: {"by_k": ...}} from results['aggregate'][backbone]['remedies']."""
    sites = _ordered_sites(remedies)
    if not sites:
        raise ValueError("no by_k remedies to plot")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
                         "axes.labelcolor": TEXT})
    fig, axes = plt.subplots(1, len(sites), figsize=(2.45 * len(sites), 2.9), sharey=True,
                             squeeze=False)
    ks_all = set()
    for ax, site in zip(axes[0], sites):
        ax.axhline(float(target), color=MUTED, lw=0.8, ls=(0, (1, 2)))
        ax.axhline(floor, color=MUTED, lw=0.6, ls=(0, (4, 3)), alpha=0.6)
        for tpl, label, col, mk, ls in STRATEGIES:
            d = series(remedies[site], tpl.format(t=target))
            if not d:
                continue
            k = np.array(sorted(d)); ks_all |= set(k)
            m = np.array([d[i][0] for i in k], float)
            lo = np.array([np.nan if d[i][1] is None else d[i][1] for i in k], float)
            hi = np.array([np.nan if d[i][2] is None else d[i][2] for i in k], float)
            ax.fill_between(k, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(k, m, color=col, lw=2, ls=ls, marker=mk, ms=4.5, label=label,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xscale("log")
        ax.set_title(SITE_LABELS.get(site, site), fontsize=8.5)
        ax.set_xlabel("Local positive cases $k$")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_ylim(0, 1.02)
    for ax in axes[0]:
        ax.set_xticks(sorted(ks_all)); ax.set_xticklabels([str(k) for k in sorted(ks_all)])
        ax.minorticks_off()
    axes[0][0].set_ylabel("External sensitivity")
    axes[0][0].text(axes[0][0].get_xlim()[0], float(target) + 0.012, f" target {target}",
                    fontsize=8, color=MUTED, va="bottom")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    if watermark:
        fig.suptitle(watermark, color="red", fontsize=9)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


FA_STRATEGIES = [s for s in STRATEGIES if s[0] in ("R2@{t}", "R6@{t}", "oracle@{t}")]


def plot_false_alerts_by_k(remedies: dict, out_path, target: str = "0.80",
                           watermark: str | None = None):
    """False alerts per 1000 patients (mean and 2.5-97.5% of repetitions) against
    the number k of local positives, for R2, R6 and the oracle; one panel per site."""
    sites = _ordered_sites(remedies)
    if not sites:
        raise ValueError("no by_k remedies to plot")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
                         "axes.labelcolor": TEXT})
    fig, axes = plt.subplots(1, len(sites), figsize=(2.45 * len(sites), 2.9), sharey=True,
                             squeeze=False)
    ks_all, ymax = set(), 0.0
    for ax, site in zip(axes[0], sites):
        for tpl, label, col, mk, ls in FA_STRATEGIES:
            d = series(remedies[site], tpl.format(t=target), "false_alerts_per_1000")
            if not d:
                continue
            k = np.array(sorted(d)); ks_all |= set(k)
            m = np.array([d[i][0] for i in k], float)
            lo = np.array([np.nan if d[i][1] is None else d[i][1] for i in k], float)
            hi = np.array([np.nan if d[i][2] is None else d[i][2] for i in k], float)
            ymax = max(ymax, np.nanmax(hi) if np.isfinite(hi).any() else np.nanmax(m))
            ax.fill_between(k, lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(k, m, color=col, lw=2, ls=ls, marker=mk, ms=4.5, label=label,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xscale("log")
        ax.set_title(SITE_LABELS.get(site, site), fontsize=8.5)
        ax.set_xlabel("Local positive cases $k$")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for ax in axes[0]:
        ax.set_xticks(sorted(ks_all)); ax.set_xticklabels([str(k) for k in sorted(ks_all)])
        ax.minorticks_off()
        ax.set_ylim(0, ymax * 1.08 if ymax > 0 else 1)
    axes[0][0].set_ylabel(f"False alerts per 1000 patients (target {target})")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    if watermark:
        fig.suptitle(watermark, color="red", fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
