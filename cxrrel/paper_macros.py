"""Macros and tables used by the JHIR manuscript (paper/main.tex).

Every number quoted in the text of the manuscript is written here, from
outputs/analysis/results.json, into two files:

* results/numbers_paper.tex : one \\newcommand per number, with the same
  names as the RESULTS block of main.tex;
* results/tab_price.tex     : body of the table "per 1000 patients".

Conventions (fixed with the analysis plan, SAP v1.2):
* ResNet-50 numbers are the mean over the three seeds (aggregate block);
  site-level 95% CIs are the patient-level bootstrap of that mean
  (uncertainty block).
* Remedy numbers are means over repetitions (then over seeds); the
  2.5-97.5% interval is the interval over repetitions.
* The price of the guarantee is quoted at k = 50 local positive cases
  (KGUAR, fixed before any result); the verdict uses the median share of
  flagged patients (> 50% = "too costly").
* R7 is quoted at n = 1000 local patients (largest planned n).
"""
from __future__ import annotations

import math
from pathlib import Path

XX = r"\XX"
KGUAR = "50"
KMAX = "200"
NR7 = "1000"
SITES = {"Chex": "external_chexpert", "Vindr": "external_vindr"}


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def _mean(node):
    """Value of an aggregate leaf {mean, sd, n}, or a plain number."""
    if isinstance(node, dict):
        node = node.get("mean")
    if node is None or (isinstance(node, float) and not math.isfinite(node)):
        return None
    return float(node)


def thousands(n) -> str:
    """26684 -> 26\\,684 (thin space, as in Springer style)."""
    if n is None:
        return XX
    s = f"{int(round(n)):,}"
    return s.replace(",", r"\,")


def num(v, nd=3) -> str:
    return XX if v is None else f"{v:.{nd}f}"


def pct(v, nd=1, sign=False) -> str:
    return XX if v is None else f"{100 * v:.{nd}f}" + (r"\%" if sign else "")


def integer(v) -> str:
    return XX if v is None else str(int(math.floor(v + 0.5)))


def fmt_p(p) -> str:
    """For use after a $p$ in math mode: '<0.001' or '=0.009'."""
    if p is None:
        return XX
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def interval(lo, hi, nd=3, as_pct=False) -> str:
    if lo is None or hi is None:
        return f"[{XX}, {XX}]"
    if as_pct:
        return f"[{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"[{lo:.{nd}f}, {hi:.{nd}f}]"


def build_macros(res: dict) -> dict[str, str]:
    m: dict[str, str] = {}
    co = res.get("cohorts", {})
    unc = _get(res, "uncertainty", "sets") or {}
    A = _get(res, "aggregate", "resnet50") or {}
    B = _get(res, "aggregate", "biomedclip_probe") or {}

    # ---------------- cohorts ----------------
    rs, ch, vd = co.get("rsna", {}), co.get("chexpert", {}), co.get("vindr", {})
    m["NrsnaPat"] = thousands(rs.get("n_patients"))
    m["Prevrsna"] = pct(rs.get("prevalence"))
    m["NrsnaCal"] = thousands(_get(rs, "split_sizes", "cal"))
    m["NrsnaTest"] = thousands(_get(rs, "split_sizes", "test"))
    m["NchexPat"] = thousands(ch.get("n_patients"))
    m["Prevchex"] = pct(ch.get("prevalence"))
    m["NvindrImg"] = thousands(vd.get("n_images"))
    m["Prevvindr"] = pct(vd.get("prevalence"))
    m["MissDemoVindr"] = pct(vd.get("subgroup_missing"))
    m["NposRsna"] = thousands(rs["n_patients"] * rs["prevalence"]) if rs.get("n_patients") else XX
    m["NposChex"] = thousands(_get(unc, "external_chexpert", "counts", "n_pos"))
    m["NposVindr"] = thousands(_get(unc, "external_vindr", "counts", "n_pos"))
    for tag, c in (("Rsna", rs), ("Chex", ch), ("Vindr", vd)):
        miss = c.get("sex_missing") or 0.0
        fem = c.get("female")
        # share of women among units with a recorded sex
        m[f"Fem{tag}"] = pct(fem / (1 - miss)) if fem is not None and miss < 1 else XX
        m[f"SexMiss{tag}"] = pct(miss)
        m[f"Age{tag}"] = integer(c.get("age_median"))
        m[f"AP{tag}"] = pct(c.get("ap_fraction"))

    # ---------------- R0: transport of the internal protocol ----------------
    for tag, key in (("int", "internal_test"), ("chex", "external_chexpert"), ("vindr", "external_vindr")):
        u = unc.get(key, {})
        T = tag.capitalize() if tag != "int" else "Int"
        au = u.get("auroc", {})
        m[f"AUC{tag}"] = num(au.get("mean"))
        m[f"AUC{tag}CI"] = interval(au.get("ci_low"), au.get("ci_high"))
        se = u.get("sensitivity", {})
        m[f"Sens{T}"] = pct(se.get("mean"), sign=True)
        m[f"Sens{T}CI"] = interval(se.get("ci_low"), se.get("ci_high"), as_pct=True)
        cnt = u.get("counts", {})
        m[f"Sens{T}NN"] = (f"{integer(cnt.get('tp_mean'))}/{thousands(cnt.get('n_pos'))}"
                           if cnt else XX)
        sp = u.get("specificity", {})
        m[f"Spec{T}"] = pct(sp.get("mean"), sign=True)
        ec = u.get("ece_cal", {})
        m[f"ECE{tag}"] = num(ec.get("mean"))
        m[f"ECE{tag}CI"] = interval(ec.get("ci_low"), ec.get("ci_high"))
        cv, cp = u.get("coverage", {}), u.get("coverage_pos", {})
        m[f"Cov{T}"] = pct(cv.get("mean"), sign=True)
        m[f"CovPos{T}"] = pct(cp.get("mean"), sign=True)
        m[f"CovPos{T}CI"] = interval(cp.get("ci_low"), cp.get("ci_high"), as_pct=True)

    # ---------------- remedies by number of local positives ----------------
    for tag, key in SITES.items():
        bk = _get(A, "remedies", key, "by_k") or {}
        K = bk.get(KGUAR, {})
        KM = bk.get(KMAX, {})
        allm = lambda node, metric, stat="mean": _mean(_get(node, "all", metric, stat))

        m[f"SensRone{tag}"] = pct(allm(K.get("R1", {}), "sensitivity"), sign=True)
        s2 = _mean(_get(K, "R2@0.80", "share_sens_ge_0.75"))
        m[f"ShareRtwoBelow{tag}"] = pct(1 - s2, 0) if s2 is not None else XX
        m[f"SensRtwo{tag}"] = pct(allm(K.get("R2@0.80", {}), "sensitivity"), sign=True)
        m[f"SensRtwo{tag}Int"] = interval(allm(K.get("R2@0.80", {}), "sensitivity", "p025"),
                                          allm(K.get("R2@0.80", {}), "sensitivity", "p975"), as_pct=True)
        for rem, name in (("R2@0.80", "Rtwo"), ("R6@0.80", "Rsix")):
            km = _mean(_get(bk, "k_min", rem))
            m[f"Kmin{name}{tag}"] = integer(km) if km is not None else "not reached"
        m[f"NmedKguar{tag}"] = thousands(_mean(_get(K, "n_local", "median")))
        R6 = K.get("R6@0.80", {})
        m[f"SensGuar{tag}"] = pct(allm(R6, "sensitivity"), sign=True)
        m[f"SensGuar{tag}Int"] = interval(allm(R6, "sensitivity", "p025"),
                                          allm(R6, "sensitivity", "p975"), as_pct=True)
        sh6 = _mean(R6.get("share_sens_ge_0.75"))
        m[f"ShareGuarAbove{tag}"] = pct(sh6) if sh6 is not None else XX
        m[f"FAguar{tag}"] = integer(allm(R6, "false_alerts_per_1000"))
        m[f"MissGuar{tag}"] = num(allm(R6, "missed_per_1000"), 1)
        m[f"SpecGuar{tag}"] = pct(allm(R6, "specificity"), sign=True)
        fl = _mean(R6.get("median_flagged_share"))
        m[f"FlagGuar{tag}"] = pct(fl, sign=True)
        tc = _mean(R6.get("too_costly"))
        m[f"Verdict{tag}"] = XX if tc is None else ("too costly" if tc >= 0.5 else "not too costly")
        m[f"FAoracle{tag}"] = integer(allm(K.get("oracle@0.80", {}), "false_alerts_per_1000"))
        m[f"FARtwo{tag}"] = integer(allm(K.get("R2@0.80", {}), "false_alerts_per_1000"))
        m[f"FAguarMax{tag}"] = integer(allm(KM.get("R6@0.80", {}), "false_alerts_per_1000"))
        R4 = K.get("R4", {})
        m[f"CovPosRfour{tag}"] = pct(allm(R4, "coverage_pos"), sign=True)
        m[f"DefRfour{tag}"] = integer(allm(R4, "deferred_per_1000"))
        # foundation model, same k
        R6b = _get(B, "remedies", key, "by_k", KGUAR, "R6@0.80") or {}
        m[f"FAguar{tag}Bio"] = integer(allm(R6b, "false_alerts_per_1000"))
        flb = _mean(R6b.get("median_flagged_share"))
        m[f"FlagGuar{tag}Bio"] = pct(flb, sign=True)
        tcb = _mean(R6b.get("too_costly"))
        m[f"Verdict{tag}Bio"] = XX if tcb is None else ("too costly" if tcb >= 0.5 else "not too costly")
        m[f"AUCbio{tag}"] = num(_mean(_get(B, "sets", key, "auroc")))
        m[f"DeLong{tag}"] = fmt_p(_get(res, "model_comparison", "biomedclip_probe", key, "delong_p"))
        # R7, n = 1000 (and R2 at the same n, same target, for comparison)
        R7 = _get(A, "remedies_r7", key, NR7, "R7@0.80") or {}
        m[f"AUCRseven{tag}"] = num(allm(R7, "auroc"))
        m[f"AUCRseven{tag}Int"] = interval(allm(R7, "auroc", "p025"), allm(R7, "auroc", "p975"))
        m[f"SensRseven{tag}"] = pct(allm(R7, "sensitivity"), sign=True)
        m[f"FARseven{tag}"] = integer(allm(R7, "false_alerts_per_1000"))
        R2n = _get(A, "remedies", key, "by_n", NR7, "R2@0.80") or {}
        m[f"FARtwoN{tag}"] = integer(allm(R2n, "false_alerts_per_1000"))
        m[f"SensRtwoN{tag}"] = pct(allm(R2n, "sensitivity"), sign=True)
    m["AUCbioInt"] = num(_mean(_get(B, "sets", "internal_test", "auroc")))
    m["DeLongInt"] = fmt_p(_get(res, "model_comparison", "biomedclip_probe", "internal_test", "delong_p"))
    return m


def price_table(res: dict) -> str:
    """Rows of the 'per 1000 patients' table (k = 50 / 200, ResNet-50)."""
    A = _get(res, "aggregate", "resnet50") or {}
    rows = []
    names = {"Chex": "CheXpert", "Vindr": "VinDr-CXR"}
    for tag, key in SITES.items():
        bk = _get(A, "remedies", key, "by_k") or {}

        def v(k, rem, metric):
            return integer(_mean(_get(bk, k, rem, "all", metric, "mean")))

        def pair(rem, metric):
            return f"{v(KGUAR, rem, metric)} / {v(KMAX, rem, metric)}"

        site = rf"\multirow{{5}}{{*}}{{{names[tag]}}}"
        rows.append(f"{site} & R0 & {v(KGUAR, 'R0', 'flagged_per_1000')} & "
                    f"{v(KGUAR, 'R0', 'missed_per_1000')} & {v(KGUAR, 'R0', 'false_alerts_per_1000')} & -- \\\\")
        for rem, lab in (("R2@0.80", "R2"), ("R6@0.80", "R6")):
            rows.append(f" & {lab} ($k={KGUAR}$ / {KMAX}) & {pair(rem, 'flagged_per_1000')} & "
                        f"{pair(rem, 'missed_per_1000')} & {pair(rem, 'false_alerts_per_1000')} & -- \\\\")
        rows.append(f" & R4 ($k={KGUAR}$ / {KMAX}) & -- & {pair('R4', 'set_missed_per_1000')} & "
                    f"{pair('R4', 'set_false_alerts_per_1000')} & {pair('R4', 'deferred_per_1000')} \\\\")
        rows.append(f" & Oracle & {v(KGUAR, 'oracle@0.80', 'flagged_per_1000')} & "
                    f"{v(KGUAR, 'oracle@0.80', 'missed_per_1000')} & "
                    f"{v(KGUAR, 'oracle@0.80', 'false_alerts_per_1000')} & -- \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    return "\n".join(rows) + "\n"


def write_paper_files(res: dict, results_dir: Path) -> None:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    mac = build_macros(res)
    lines = ["% generated by cxrrel.paper_macros from results.json -- do not edit"]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in mac.items()]
    # rows of the price table as a macro: \input cannot be used inside a tabular
    lines.append("\\newcommand{\\PriceRows}{%\n" + price_table(res) + "}")
    (results_dir / "numbers_paper.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (results_dir / "tab_price.tex").write_text(
        "% generated by cxrrel.paper_macros -- do not edit\n" + price_table(res), encoding="utf-8")


# ======================================================================
#  Supplementary tables (Online Resource 1, ESM_1)
# ======================================================================
SITE_LABEL = {"external_chexpert": "CheXpert", "external_vindr": "VinDr-CXR",
              "internal_test": "RSNA test"}
K_GRID = ["10", "25", "50", "100", "200"]
N_GRID = ["50", "100", "200", "500", "1000"]
REM_LABEL = {"R0": "R0 internal", "R1": "R1 local $T$, $\\hat q$", "youden": "Local Youden",
             "R2@0.80": "R2 naive", "R5@0.80": "R5 = R1 + R2", "R6@0.80": "R6 guarantee",
             "oracle@0.80": "Oracle", "R2@0.90": "R2 naive", "R5@0.90": "R5 = R1 + R2",
             "R6@0.90": "R6 guarantee", "oracle@0.90": "Oracle",
             "R3": "R3 marginal sets", "R4": "R4 class-cond.\\ sets"}


def _tab(cols: str, header: list[str], rows: list[str]) -> str:
    return ("\\begin{tabular}{" + cols + "}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\botrule\n\\end{tabular}\n")


def _cell_remedy(node: dict) -> list[str]:
    """sensitivity mean [2.5-97.5], false alerts/1000, flagged %, share sens>=0.75, status."""
    na = _mean(node.get("not_applicable"))
    fb = _mean(node.get("fallback_rate"))
    a = lambda metric, stat="mean": _mean(_get(node, "all", metric, stat))
    sens = a("sensitivity")
    if sens is None:
        return [XX] * 5
    sh = _mean(node.get("share_sens_ge_0.75"))
    status = ("n.a." if na and na >= 0.5 else (f"{100 * fb:.0f}\\%" if fb else "0\\%"))
    return [f"{100 * sens:.1f} {interval(a('sensitivity', 'p025'), a('sensitivity', 'p975'), as_pct=True)}",
            integer(a("false_alerts_per_1000")), pct(a("flagged_share")),
            pct(sh, 0) if sh is not None else "--", status]


def table_remedies(block: dict, grid: list[str], remedies: list[str], axis: str) -> str:
    rows = []
    for g in grid:
        node_g = block.get(g)
        if not node_g:
            rows.append(f"{g} & \\multicolumn{{6}}{{l}}{{not evaluated (fewer than 100 positives would remain)}} \\\\")
            continue
        first = True
        for rem in remedies:
            if rem not in node_g:
                continue
            lab = f"{g}" if first else ""
            first = False
            rows.append(" & ".join([lab, REM_LABEL.get(rem, rem)] + _cell_remedy(node_g[rem])) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1] if rows and rows[-1] == "\\midrule" else rows
    return _tab("@{}llccccc@{}", [f"${axis}$", "Remedy", "Sensitivity (\\%) [2.5--97.5]",
                                   "FA/1000", "Flagged (\\%)", "Sens.\\,$\\ge$0.75 (\\%)", "Fall-back"], rows)


def table_conformal_remedies(block: dict, grid: list[str], axis: str) -> str:
    rows = []
    for g in grid:
        node_g = block.get(g)
        if not node_g:
            continue
        for i, rem in enumerate(("R0", "R1", "R3", "R4")):
            n = node_g.get(rem, {})
            a = lambda metric: _mean(_get(n, "all", metric, "mean"))
            na = _mean(n.get("not_applicable"))
            rows.append(" & ".join([g if i == 0 else "", REM_LABEL.get(rem, rem),
                                    pct(a("coverage")), pct(a("coverage_pos")), integer(a("deferred_per_1000")),
                                    integer(a("set_missed_per_1000")), integer(a("set_false_alerts_per_1000")),
                                    "n.a." if na and na >= 0.5 else "--"]) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1] if rows and rows[-1] == "\\midrule" else rows
    return _tab("@{}llcccccc@{}", [f"${axis}$", "Sets", "Coverage (\\%)", "Cov.\\ positives (\\%)",
                                    "Deferred/1000", "Missed/1000", "FA/1000", "Status"], rows)


def table_net_benefit(block_k: dict) -> str:
    rows = []
    for rem in ("R0", "R2@0.80", "R6@0.80", "oracle@0.80"):
        n = block_k.get(rem, {})
        cells = []
        for pt in ("0.05", "0.10", "0.20"):
            nb = _mean(_get(n, "all", f"nb_{pt}", "mean"))
            ref = _mean(_get(n, "all", f"nb_reference_{pt}", "mean"))
            cells += [num(nb), num(ref)]
        rows.append(" & ".join([REM_LABEL.get(rem, rem)] + cells) + " \\\\")
    hdr = ["Remedy"] + [f"$p_t={pt}$: {w}" for pt in ("0.05", "0.10", "0.20") for w in ("NB", "ref.")]
    return _tab("@{}lcccccc@{}", hdr, rows)


def table_r7(block: dict, r0_auc: dict) -> str:
    rows = []
    for site, by_n in block.items():
        first = True
        for n in ("500", "1000"):
            for tgt in ("0.80", "0.90"):
                node = _get(by_n, n, f"R7@{tgt}") or {}
                a = lambda metric, stat="mean": _mean(_get(node, "all", metric, stat))
                rows.append(" & ".join([SITE_LABEL.get(site, site) if first else "", n, tgt,
                                        f"{num(a('auroc'))} {interval(a('auroc', 'p025'), a('auroc', 'p975'))}",
                                        num(r0_auc.get(site)),
                                        f"{pct(a('sensitivity'))} {interval(a('sensitivity', 'p025'), a('sensitivity', 'p975'), as_pct=True)}",
                                        integer(a("false_alerts_per_1000")), pct(a("flagged_share"))]) + " \\\\")
                first = False
        rows.append("\\midrule")
    rows = rows[:-1]
    return _tab("@{}lccccccc@{}", ["Site", "$n$", "Target", "AUROC [2.5--97.5]", "AUROC R0",
                                                   "Sensitivity (\\%)", "FA/1000", "Flagged (\\%)"], rows)


VARIANT_DEF = {"S1": "CheXpert: Pneumonia only, uncertain ignored",
               "S2": "CheXpert: Pneumonia or Consolidation, uncertain = positive",
               "S3": "CheXpert: Pneumonia only, uncertain = positive",
               "S4": "VinDr-CXR: $\\ge$1 of 3 readers",
               "S5": "VinDr-CXR: $\\ge$2 of 3, Infiltration added"}


def table_label_variants(res: dict) -> str:
    A = _get(res, "aggregate", "resnet50") or {}
    unc = _get(res, "uncertainty", "sets") or {}
    rows = []
    for site, key, main in (("chexpert", "external_chexpert", "Main: Pneumonia or Consolidation, uncertain ignored"),
                            ("vindr", "external_vindr", "Main: $\\ge$2 of 3, Consolidation or Lung Opacity")):
        S = _get(A, "sets", key) or {}
        rows.append(" & ".join([main, thousands(_mean(S.get("n_pos"))), pct(_mean(S.get("prevalence"))),
                                num(_mean(S.get("auroc"))), pct(_mean(S.get("sensitivity"))),
                                pct(_mean(S.get("specificity")))]) + " \\\\")
        for v in sorted((_get(A, "label_variants", site) or {})):
            n = A["label_variants"][site][v]
            npos = _mean(n.get("n_pos")) or _mean(_get(n, "marginal", "n_pos")) or _mean(_get(n, "class_conditional", "n_pos"))
            nneg = _mean(n.get("n_neg")) or _mean(_get(n, "marginal", "n_neg")) or _mean(_get(n, "class_conditional", "n_neg"))
            prev = _mean(n.get("prevalence"))
            if prev is None and npos is not None and nneg:
                prev = npos / (npos + nneg)
            rows.append(" & ".join([f"{v}: {VARIANT_DEF.get(v, v)}", thousands(npos), pct(prev),
                                    num(_mean(n.get("auroc"))), pct(_mean(n.get("sensitivity"))),
                                    pct(_mean(n.get("specificity")))]) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    return _tab("@{}p{0.42\\textwidth}ccccc@{}", ["Endpoint", "Positives", "Prev.\\ (\\%)", "AUROC",
                                                  "Sens.\\ (\\%)", "Spec.\\ (\\%)"], rows)


def table_model_comparison(res: dict) -> str:
    mc = _get(res, "model_comparison", "biomedclip_probe") or {}
    rows = []
    for key in ("internal_test", "external_chexpert", "external_vindr"):
        c = mc.get(key, {})
        if not c:
            continue
        rows.append(" & ".join([SITE_LABEL[key], num(c.get("auroc_ref")), num(c.get("auroc_other")),
                                "$p" + fmt_p(c.get("delong_p")) + "$",
                                f"{pct(c.get('sens_ref'))} ({c.get('tp_ref')}/{c.get('n_pos')})",
                                f"{pct(c.get('sens_other'))} ({c.get('tp_other')}/{c.get('n_pos')})",
                                "$p" + fmt_p(c.get("mcnemar_p")) + "$"]) + " \\\\")
    return _tab("@{}lcccccc@{}", ["Set", "AUROC ens.", "AUROC BiomedCLIP", "DeLong",
                                  "Sens.\\ ens.\\ (\\%)", "Sens.\\ BiomedCLIP (\\%)", "McNemar"], rows)


def table_repro(repro: dict) -> str:
    rows = []
    obs = _get(repro, "observed", "per_seed") or {}
    pub = repro.get("published_comparison") or {}
    for key, lab in (("internal_test", "RSNA test"), ("external_chexpert", "CheXpert")):
        for metric, mlab, nd in (("auroc", "AUROC", 3), ("sensitivity_pct", "Sensitivity (\\%)", 1)):
            seeds = (obs.get(key) or {}).get(metric) or []
            pc = pub.get(f"{key}/{metric}") or {}
            fmt = lambda v, nd=nd: f"{v:.{nd}f}"
            rows.append(" & ".join([lab, mlab] + [fmt(v) for v in seeds]
                                   + [fmt(pc["observed"]) if pc else XX, fmt(pc["published"]) if pc else XX]) + " \\\\")
    return _tab("@{}llccccc@{}", ["Set", "Metric", "Seed 0", "Seed 1", "Seed 2", "This study", "Earlier version"], rows)


def write_supplement_tables(res: dict, repro: dict | None, results_dir: Path) -> None:
    d = Path(results_dir)
    d.mkdir(parents=True, exist_ok=True)
    A = _get(res, "aggregate", "resnet50") or {}
    B = _get(res, "aggregate", "biomedclip_probe") or {}
    out = {}
    for tag, key in SITES.items():
        bk = _get(A, "remedies", key, "by_k") or {}
        bn = _get(A, "remedies", key, "by_n") or {}
        out[f"esm_k080_{tag}"] = table_remedies(bk, K_GRID, ["R0", "R1", "youden", "R2@0.80", "R5@0.80", "R6@0.80", "oracle@0.80"], "k")
        out[f"esm_k090_{tag}"] = table_remedies(bk, K_GRID, ["R2@0.90", "R5@0.90", "R6@0.90", "oracle@0.90"], "k")
        out[f"esm_kconf_{tag}"] = table_conformal_remedies(bk, K_GRID, "k")
        out[f"esm_n080_{tag}"] = table_remedies(bn, N_GRID, ["R0", "R1", "R2@0.80", "R5@0.80", "R6@0.80", "oracle@0.80"], "n")
        out[f"esm_bio_{tag}"] = table_remedies(_get(B, "remedies", key, "by_k") or {}, K_GRID,
                                               ["R0", "R2@0.80", "R6@0.80", "oracle@0.80"], "k")
        out[f"esm_nb_{tag}"] = table_net_benefit(bk.get(KGUAR, {}))
    r0_auc = {k: _mean(_get(A, "sets", k, "auroc")) for k in SITES.values()}
    out["esm_r7"] = table_r7(_get(A, "remedies_r7") or {}, r0_auc)
    out["esm_labels"] = table_label_variants(res)
    out["esm_models"] = table_model_comparison(res)
    if repro:
        out["esm_repro"] = table_repro(repro)
    for name, txt in out.items():
        (d / f"{name}.tex").write_text("% generated by cxrrel.paper_macros -- do not edit\n" + txt, encoding="utf-8")
