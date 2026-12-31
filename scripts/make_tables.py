"""LaTeX tables and the numbers quoted in the text, computed from the CSV results.

Run ``python scripts/make_tables.py results/tables results/latex data``.  Writes
``results_macros.tex`` (one \\newcommand per quoted number) and one ``tab_*.tex``
file per table.  Relative differences are printed with two significant digits.
Sections whose CSV files are missing are skipped, so that a partial run still
produces the tables it can.
"""
from __future__ import annotations

import pathlib
import re
import sys

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- formatting
def sig2(v):
    """Two significant digits, plain decimal for 1e-3 <= |v| < 1e4."""
    if v == 0 or not np.isfinite(v):
        return "0" if v == 0 else str(v)
    s = f"{v:.2g}"
    if "e" in s:
        return f"{v:.{max(0, 1 - int(np.floor(np.log10(abs(v)))))}f}"
    return s


def pct(v):
    """A fraction as a percentage with two significant digits."""
    return f"{sig2(100 * v)}\\%"


def sci(v):
    """Two significant digits in scientific notation (math mode), or a percentage
    for values of at least 1e-3."""
    v = float(v)
    if not np.isfinite(v):          # e.g. a reference not computed in --quick mode
        return "n/a"
    if v == 0:
        return "0"
    if abs(v) >= 1e-3:
        return pct(v)
    m, e = f"{v:.1e}".split("e")
    e = int(e)
    return f"${m}\\times 10^{{{e}}}$"


def thousands(n):
    return f"{int(n):,}".replace(",", "{,}")


def short_policy(name):
    return re.sub(r"\(T=[^)]*\)", "", name)


def tfmt(name, d=3):
    return re.sub(r"T=([0-9.]+)", lambda m_: f"T={float(m_.group(1)):.{d}g}", name)


_SIGN = re.compile(r"(?<=[\s&(])([-+])(?=\d)")


def write(out, name, rows, tail="\\bottomrule"):
    """Write table rows; signs before numbers are typeset as math signs."""
    rows = [_SIGN.sub(lambda m: "$-$" if m.group(1) == "-" else "$+$", r) for r in rows]
    (out / name).write_text("\n".join(rows) + "\n" + tail + "\n")


# ---------------------------------------------------------------------- main
def main(res, out, data=None):
    res, out = pathlib.Path(res), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    M = {}
    e1_section(res, out, M)
    e2_section(res, out, M)
    e3_section(res, out, M)
    e4_section(res, out, M)
    e5_section(res, out, M)
    predictor_section(res, data, M)
    e6_section(res, out, M)
    (out / "results_macros.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n")
    return M


# ------------------------------------------------------------------------ E1
def e1_section(res, out, M):
    if not (res / "e1_table1.csv").exists():
        return
    e1 = pd.read_csv(res / "e1_table1.csv")
    e1["dev_printed"] = e1["printed_eq"] / e1["predq_fine"] - 1
    e1["dev_quad"] = (e1["predq_fine"] / e1["reference_quad"] - 1).abs()
    five = e1[e1["policy"].isin(["FIFO", "SJF", "SPJF", "PSJF", "SRPT"])]
    M["FiveMatch"] = str(int((five["printed_eq"].round(4) == five["predq_fine"].round(4)).sum()))
    M["FiveTotal"] = str(len(five))
    M["FiveMaxAbs"] = sci((five["printed_eq"] - five["predq_fine"]).abs().max())
    sp = e1[e1["policy"] == "SPRPT"]
    ps = e1[e1["policy"] == "PSPJF"]
    M["SPRPTmaxdev"] = pct(sp["dev_printed"].abs().max())
    M["SPRPTmindev"] = pct(sp["dev_printed"].abs().min())
    M["PSPJFmaxdev"] = pct(ps["dev_printed"].abs().max())
    q = e1[e1["policy"].isin(["SJF", "SPJF", "PSJF", "SRPT", "PSPJF", "SPRPT"])]
    M["AccQuadMax"] = sci(q["dev_quad"].max())
    M["AccQuadMaxCoarse"] = sci((q["predq"] / q["reference_quad"] - 1).abs().max())
    meta = pd.read_csv(res / "e1_meta.csv").iloc[0]
    M["AtomsY"] = thousands(meta["atoms_y"])
    M["AtomsYFine"] = thousands(meta["atoms_y_fine"])
    M["SecondsY"] = f"{e1[e1['policy'].isin(['SPJF', 'PSPJF', 'SPRPT'])]['seconds'].median():.1f}"
    # truncation of the PSPJF integrals, as in the original computation
    tr = pd.read_csv(res / "e1_pspjf_truncation.csv")
    M["PTailFifty"] = sci(tr["p_tail"].iloc[0])
    M["TruncMaxAbs"] = sci((tr["truncated"] - tr["printed_eq"]).abs().max())
    M["TruncMatch"] = str(int((tr["truncated"].round(4) == tr["printed_eq"].round(4)).sum()))
    M["TruncTotal"] = str(len(tr))
    r99 = tr[np.isclose(tr["lam"], 0.99)].iloc[0]
    M["TruncNineNine"] = f"{r99['truncated']:.4f}"
    M["TruncWaitNineNine"] = f"{r99['waiting_only']:.4f}"
    off = tr[tr["truncated"].round(4) != tr["printed_eq"].round(4)]
    if len(off):                                  # the cases that differ in the last digit
        r = off.iloc[0]
        M["TruncOffLam"] = f"{r['lam']:g}"
        M["TruncOffVal"] = f"{r['truncated']:.4f}"
        M["TruncOffPrinted"] = f"{r['printed_eq']:.4f}"
    M["TruncResCheck"] = sci(tr["residence_check"].abs().max() if tr["residence_check"].abs().max() > 0 else 0)
    rows = [f"{r['lam']:g} & {r['full']:.4f} & {r['truncated']:.4f} & {r['waiting_only']:.4f} & "
            f"{r['printed_eq']:.4f} \\\\" for _, r in tr.iterrows()]
    write(out, "tab_trunc.tex", rows)
    # benchmark table (PSPJF and SPRPT)
    lsim = pd.read_csv(res / "e1_long_simulation_20reps.csv")
    rows = []
    for lam in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]:
        a = ps[np.isclose(ps["lam"], lam)].iloc[0]
        b = sp[np.isclose(sp["lam"], lam)].iloc[0]
        s = lsim[(lsim["policy"] == "SPRPT") & np.isclose(lsim["lam"], lam)]
        simtxt = f"{s['sim_mean'].iloc[0]:.4f}\\,$\\pm$\\,{s['sim_hw95'].iloc[0]:.4f}" if len(s) else ""
        rows.append(f"{lam:g} & {a['predq_fine']:.4f} & {a['reference_quad']:.4f} & {a['printed_eq']:.4f} & "
                    f"{b['predq_fine']:.4f} & {b['reference_quad']:.4f} & {b['printed_eq']:.4f} & "
                    f"{b['printed_sim']:.4f} & {simtxt} \\\\")
    write(out, "tab_benchmark.tex", rows)
    for _, r in lsim.iterrows():
        key = f"Sim{r['policy']}" + {8: "Eight", 9: "Nine"}[int(round(r["lam"] * 10))]
        M[key] = f"{r['sim_mean']:.4f}\\,$\\pm$\\,{r['sim_hw95']:.4f}"
    full = []
    for lam in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]:
        cells = [f"{lam:g}"]
        for pol in ["FIFO", "SJF", "SPJF", "PSJF", "PSPJF", "SRPT", "SPRPT"]:
            r = e1[(e1["policy"] == pol) & np.isclose(e1["lam"], lam)].iloc[0]
            cells.append(f"{r['predq_fine']:.4f}")
        full.append(" & ".join(cells) + " \\\\")
    write(out, "tab_benchmark_full.tex", full)


# ------------------------------------------------------------------------ E2
VARIANTS = ("np", "p", "p_front")


def e2_section(res, out, M):
    p = res / "e2_onebit.csv"
    if not p.exists():
        return
    e2 = pd.read_csv(p)
    cols = [f"{b}_{v}" for b in ("thr", "pred") for v in VARIANTS]
    M["OneBitDiscMax"] = sci(max((e2[c + "_disc"] / e2[c] - 1).abs().max() for c in cols))
    M["OneBitSolveMax"] = sci(max(e2[c + "_solve_check"].abs().max() for c in cols))
    ee = e2[e2["sizes"] == "exp"]
    M["OneBitBesselMax"] = sci(max((ee["pred_p_front"] / ee["bessel_p_front_at_T"] - 1).abs().max(),
                                   (ee["pred_np"] / ee["bessel_np_at_T"] - 1).abs().max()))
    lo = e2[e2["lam"] <= 0.95]
    devs = []
    for col in ("thr_np", "pred_np", "SRPT", "SPRPT", "FIFO"):
        d = (lo[col] / lo["printed_" + col] - 1).abs()
        if col == "FIFO":
            d = d[~((lo["sizes"] == "weibull") & np.isclose(lo["lam"], 0.9))]
        devs.append(d.max())
    M["OneBitNPmaxdev"] = pct(max(devs))
    l9 = e2[e2["lam"] <= 0.9 + 1e-9]
    ex9 = l9[l9["sizes"] == "exp"]
    M["OneBitPfcfsDev"] = pct((1 - ex9["thr_p"] / ex9["printed_thr_p"]).max())
    wb9 = l9[l9["sizes"] == "weibull"]
    M["OneBitPfcfsWeib"] = pct((wb9["pred_p"] / wb9["printed_pred_p"] - 1).max())
    d = pd.concat([(l9["thr_p_front"] / l9["printed_thr_p_front"] - 1).abs(),
                   (l9["pred_p_front"] / l9["printed_pred_p_front"] - 1).abs()])
    M["OneBitFrontDev"] = pct(d.max())
    wb = e2[e2["sizes"] == "weibull"].set_index("lam")
    M["OneBitWeibNF"] = pct(wb.loc[0.95, "printed_pred_p_front"] / wb.loc[0.95, "pred_p_front"] - 1)
    M["OneBitWeibNE"] = pct(wb.loc[0.98, "printed_pred_p_front"] / wb.loc[0.98, "pred_p_front"] - 1)
    simp = res / "e2_onebit_sim.csv"
    if simp.exists():
        s = pd.read_csv(simp).iloc[0]
        M["OneBitSimWeib"] = f"{s['sim_mean']:.2f}\\,$\\pm$\\,{s['sim_hw95']:.2f}"
        M["OneBitPredqWeib"] = f"{s['predq']:.2f}"
    # supplement: one table per bit (perfect, predicted)
    for b, name in (("thr", "tab_onebit_thr.tex"), ("pred", "tab_onebit_pred.tex")):
        rows = []
        for _, r in e2.iterrows():
            fam = "Exp" if r["sizes"] == "exp" else "Weibull"
            rows.append(f"{fam} & {r['lam']:g} & {r[b + '_np']:.3f} ({r['printed_' + b + '_np']:.3f}) & "
                        f"{r[b + '_np_T']:.3g} & {r[b + '_p']:.3f} & {r[b + '_p_T']:.3g} & "
                        f"{r[b + '_p_front']:.3f} ({r['printed_' + b + '_p_front']:.3f}) & "
                        f"{r[b + '_p_front_T']:.3g} \\\\")
        write(out, name, rows)
    rows = []
    for _, r in e2.iterrows():
        fam = "Exp" if r["sizes"] == "exp" else "Weibull"
        rows.append(f"{fam} & {r['lam']:g} & {r['FIFO']:.3f} ({r['printed_FIFO']:.3f}) & "
                    f"{r['SRPT']:.3f} ({r['printed_SRPT']:.3f}) & {r['SPRPT']:.3f} ({r['printed_SPRPT']:.3f}) \\\\")
    write(out, "tab_onebit_base.tex", rows)


# ------------------------------------------------------------------------ E3
def e3_section(res, out, M):
    p = res / "e3_simulation.csv"
    if not p.exists():
        return
    e3 = pd.read_csv(p)
    e3["within"] = (e3["sim_mean"] - e3["predq"]).abs() <= e3["sim_hw95"]
    e3["short"] = e3["policy"].map(short_policy)
    e3["absrel"] = e3["rel_diff"].abs()
    e3["hwrel"] = e3["sim_hw95"] / e3["sim_mean"]
    M["SimPolicies"] = str(e3["short"].nunique())
    M["SimCases"] = str(len(e3))
    M["SimWithin"] = str(int(e3["within"].sum()))
    M["SimWithinPct"] = pct(e3["within"].mean())
    M["SimMedRel"] = pct(e3["absrel"].median())
    M["SimMaxAbsZ"] = f"{e3['z'].abs().max():.2f}"
    M["SimPredqSec"] = f"{e3['seconds_predq'].median():.2f}"
    M["SimSimSec"] = f"{e3['seconds_sim'].median():.1f}"
    M["SimSimMax"] = f"{e3['seconds_sim'].max():.0f}"
    M["SimMedHW"] = pct(e3["hwrel"].median())
    M["SimMedHWlow"] = pct(e3[np.isclose(e3["load"], 0.5)]["hwrel"].median())
    M["SimMedHWhigh"] = pct(e3[np.isclose(e3["load"], 0.95)]["hwrel"].median())
    rows = []
    for pol, g in e3.groupby("short", sort=False):
        rows.append(f"{pol.replace('_', ' ')} & {len(g)} & {int(g['within'].sum())} & "
                    f"{sig2(100 * g['absrel'].median())}\\% & {g['z'].abs().max():.2f} \\\\")
    write(out, "tab_simcheck.tex", rows)
    rows = []
    for _, r in e3.iterrows():
        rows.append(f"{r['family']} & {tfmt(r['policy'])} & {r['load']:g} & {r['predq']:.4f} & "
                    f"{r['sim_mean']:.4f} & {r['sim_hw95']:.4f} & {r['z']:+.2f} \\\\")
    write(out, "tab_simcheck_full.tex", rows)
    # Gittins dominance within the simulation set
    g = e3.set_index(["family", "load", "short"])["predq"]
    dom, cases = 0, 0
    for (fam, ld), _ in e3.groupby(["family", "load"]):
        if (fam, ld, "Gittins[lab]") not in g.index:
            continue
        gi = g[(fam, ld, "Gittins[lab]")]
        for other in ("FIFO", "FB", "1bit-P", "1bit-P-front", "4-class-NP"):
            if (fam, ld, other) in g.index:
                cases += 1
                dom += int(gi <= g[(fam, ld, other)] * (1 + 1e-9))
    M["GittinsDomCases"] = str(cases)
    M["GittinsDomOK"] = str(dom)
    M["GittinsExpNF"] = f"{g[('Exp', 0.95, 'Gittins[lab]')]:.2f}"
    M["FourNPExpNF"] = f"{g[('Exp', 0.95, '4-class-NP')]:.2f}"
    M["FBExpNF"] = f"{g[('Exp', 0.95, 'FB')]:.2f}"
    gp = res / "e3_gittins.csv"
    if gp.exists():
        gs = pd.read_csv(gp)
        M["GittinsBinsMax"] = pct((gs["gittins_48_12"] / gs["gittins_24_8"] - 1).abs().max())
        M["GittinsBinsCoarse"] = pct((gs["gittins_6_2"] / gs["gittins_48_12"] - 1).abs().max())
        M["GittinsSecTwentyFour"] = f"{gs['seconds_24_8'].median():.0f}"
        rows = []
        for _, r in gs.iterrows():
            rows.append(f"{r['family']} & {r['load']:g} & {r['FB']:.3f} & {r['1bit-P']:.3f} & "
                        f"{r['4-class-NP']:.3f} & {r['4-class-P']:.3f} & {r['gittins_6_2']:.3f} & "
                        f"{r['gittins_12_4']:.3f} & {r['gittins_24_8']:.3f} & {r['gittins_48_12']:.3f} \\\\")
        write(out, "tab_gittins.tex", rows)


# ------------------------------------------------------------------------ E4
def e4_section(res, out, M):
    pa = res / "e4_accuracy.csv"
    if pa.exists():
        ac = pd.read_csv(pa)
        rt = pd.read_csv(res / "e4_runtime.csv")
        M["RefAtoms"] = thousands(ac["reference_atoms"].iloc[0])
        nx64 = ac[ac["nx"] == 64]
        M["AccAtoms"] = thousands(nx64["atoms"].iloc[0])
        M["AccErr"] = sci(nx64["rel_err"].abs().max())
        sp = rt[rt["policy"] == "SPRPT"].set_index("atoms")["seconds"]
        M["RunMillion"] = f"{sp.loc[10 ** 6]:.1f}"
        M["RunHundredK"] = f"{sp.loc[10 ** 5]:.2f}"
    px = res / "e4_extras.csv"
    if px.exists():
        ex = pd.read_csv(px)
        sh = ex[(ex["test"] == "shift") & (ex["shift"] <= 1e8)]
        M["ShiftMaxRel"] = sci(sh["rel_err"].abs().max())
        lf = ex[(ex["test"] == "lomax_fifo") & np.isclose(ex["alpha"], 2.05)]
        no = lf[lf["tail_atom"].astype(str) == "False"]
        yes = lf[lf["tail_atom"].astype(str) == "True"]
        M["LomaxNoAtom"] = pct(no["rel_err"].abs().max())
        M["LomaxAtom"] = sci(yes["rel_err"].abs().max())
        ls = ex[ex["test"] == "lomax_srpt"].set_index("nx")
        M["LomaxSRPTconv"] = sci(abs(ls.loc[1024, "rel_err"]))
        spc = ex[ex["test"] == "specialised_pspjf"].set_index("atoms")
        M["SpecMaxRel"] = sci(spc["rel_err"].abs().max())
        r6 = spc.loc[10 ** 6]
        M["SpecSpeedup"] = f"{r6['seconds_generic'] / r6['seconds_specialised']:.0f}"
        rows = []
        for _, r in ex.iterrows():
            if r["test"] == "lomax_fifo":
                rows.append(f"FIFO, Lomax $\\alpha={r['alpha']:g}$, tail atom {'yes' if str(r['tail_atom']) == 'True' else 'no'}, "
                            f"$\\rho={r['lam']:g}$ & {r['value']:.4f} & {r['exact']:.4f} & {sci(r['rel_err']) if abs(r['rel_err']) < 1e-3 else pct(r['rel_err'])} \\\\")
            elif r["test"] == "lomax_srpt":
                rows.append(f"SRPT, Lomax $\\alpha=2.1$, $\\rho=0.9$, {int(r['nx'])} panels & {r['value']:.6f} & "
                            f"{r['exact']:.6f} & {sci(r['rel_err'])} \\\\")
            elif r["test"] == "shift":
                rows.append(f"SPRPT, ranks shifted by $10^{{{int(round(np.log10(r['shift'])))}}}$ & {r['value']:.6f} & "
                            f"{r['exact']:.6f} & {sci(r['rel_err'])} \\\\")
            else:
                rows.append(f"PSPJF, {thousands(r['atoms'])} atoms ({r['seconds_generic']:.3f} s vs.\\ "
                            f"{r['seconds_specialised']:.4f} s) & {r['value']:.6f} & {r['exact']:.6f} & {sci(r['rel_err'])} \\\\")
        write(out, "tab_extras.tex", rows)


# ------------------------------------------------------------------------ E5
ORDER = ["Exponential(1)", "Exponential", "Uniform", "Gamma", "LogNormal", "LogLinear"]
LABEL = {"Exponential(1)": "Exponential, mean $x$", "Exponential": "Exponential, fitted",
         "Uniform": "Uniform, fitted", "Gamma": "Gamma, fitted", "LogNormal": "Lognormal, fitted",
         "LogLinear": "Log-linear, fitted"}
NONUNIF = ["Exponential(1)", "Exponential", "Gamma", "LogNormal", "LogLinear"]
MULT = ["Exponential(1)", "Exponential", "Gamma", "LogNormal"]
DSN = {"sharegpt": "ShareGPT", "alpaca": "Alpaca"}


def e5_section(res, out, M):
    p = res / "e5_atlas.csv"
    if not p.exists():
        return
    from scipy.stats import kendalltau
    at = pd.read_csv(p)
    fits = pd.read_csv(res / "e5_fits.csv")
    rg = pd.read_csv(res / "e5_regret.csv")
    rc = pd.read_csv(res / "e5_regret_C.csv") if (res / "e5_regret_C.csv").exists() else None
    mod = at[(at["model"] != "empirical") & (at["thr"] == "raw")].copy()
    mod["abs"] = mod["rel_err"].abs()
    qmod = at[(at["model"] != "empirical") & (at["thr"] == "quantile")].copy()
    qmod["abs"] = qmod["rel_err"].abs()
    cross, ins = mod[mod["fit"] == "cross"], mod[mod["fit"] == "in"]
    taus = []
    for (ds, pr, fit, fold, ld, m), g in mod.groupby(["dataset", "predictor", "fit", "fold", "load", "model"]):
        taus.append({"dataset": ds, "predictor": pr, "fit": fit, "fold": fold, "load": ld, "model": m,
                     "tau": kendalltau(g["mean_T"], g["empirical_T"]).statistic})
    taus = pd.DataFrame(taus)
    fits["ll_eval"] = pd.to_numeric(fits["loglik_eval"], errors="coerce")
    fits["ll_fit"] = pd.to_numeric(fits["loglik_per_job"], errors="coerce")

    def ll_cross(ds, pr, m):
        f = fits[(fits["dataset"] == ds) & (fits["predictor"] == pr) & (fits["model"] == m) & (fits["fit"] == "cross")]
        return f["ll_eval"].mean()

    def reg(ds, pr, m, menu="q19", transfer="raw", fit="cross"):
        r = rg[(rg["dataset"] == ds) & (rg["predictor"] == pr) & (rg["model"] == m) & (rg["menu"] == menu)
               & (rg["transfer"] == transfer) & (rg["fit"] == fit)]
        return r["regret"].max()

    for part, cmb in (("text", [("sharegpt", "text"), ("alpaca", "text")]),
                      ("length", [("sharegpt", "length"), ("alpaca", "length")])):
        rows = []
        for m in ORDER:
            cells = [LABEL[m]]
            for ds, pr in cmb:
                g = cross[(cross["model"] == m) & (cross["dataset"] == ds) & (cross["predictor"] == pr)]
                t = taus[(taus["model"] == m) & (taus["dataset"] == ds) & (taus["predictor"] == pr)
                         & (taus["fit"] == "cross")]["tau"].median()
                ll = ll_cross(ds, pr, m)
                llt = "$-\\infty$" if not np.isfinite(ll) else f"{ll:.2f}"
                cells.append(f"{llt} & {100 * g['abs'].median():.1f} & {100 * g['abs'].max():.1f} & {t:.2f} & "
                             f"{100 * reg(ds, pr, m):.1f} & {100 * reg(ds, pr, m, transfer='quantile'):.1f}")
            rows.append(" & ".join(cells) + " \\\\")
        write(out, f"tab_atlas_{part}.tex", rows, "\\midrule" if part == "text" else "\\bottomrule")
    # supplement: fitted parameters (in-sample fit on all pairs) with in-sample and held-out LL
    sym = {"theta": "\\vartheta", "alpha": "\\alpha", "c": "c", "k": "k", "mu": "\\mu",
           "sigma": "\\sigma", "a": "a", "b": "b", "lo": "r_{\\min}", "hi": "r_{\\max}"}
    rows = []
    for ds, pr in [("sharegpt", "text"), ("alpaca", "text"), ("sharegpt", "length"), ("alpaca", "length")]:
        for m in ORDER:
            f = fits[(fits["model"] == m) & (fits["dataset"] == ds) & (fits["predictor"] == pr) & (fits["fit"] == "in")].iloc[0]
            inner = f["params"].split("(", 1)[1].rstrip(")")
            parts = [kv.strip().split("=") for kv in inner.split(",") if "=" in kv]
            ptxt = ", ".join(f"${sym.get(k, k)}={v}$" for k, v in parts)
            lli = f["ll_fit"]
            llc = ll_cross(ds, pr, m)
            fmt = lambda v: "$-\\infty$" if not np.isfinite(v) else f"{v:.3f}"
            rows.append(f"{DSN[ds]} & {pr} & {LABEL[m]} & {ptxt} & {fmt(lli)} & {fmt(llc)} \\\\")
    write(out, "tab_fits.tex", rows)
    # supplement: per-policy errors (cross-fitted, load 0.9)
    cross = cross.assign(pshort=cross["policy"].map(short_policy))    # thresholds differ by fold
    pols = list(dict.fromkeys(cross["pshort"]))
    rows = []
    for ds, pr in [("sharegpt", "text"), ("alpaca", "text"), ("sharegpt", "length"), ("alpaca", "length")]:
        for m in ORDER:
            g = cross[(cross["model"] == m) & (cross["dataset"] == ds) & (cross["predictor"] == pr)
                      & np.isclose(cross["load"], 0.9)].groupby("pshort")["rel_err"].mean()
            rows.append(f"{DSN[ds]}, {pr} & {LABEL[m]} & " + " & ".join(f"{100 * g[p]:+.1f}" for p in pols) + " \\\\")
    write(out, "tab_atlas_policies.tex", rows)
    M["AtlasPolicyNames"] = ", ".join(pols)

    # ---- headline numbers (cross-fitted, raw thresholds)
    txt = cross[cross["predictor"] == "text"]
    lng = cross[cross["predictor"] == "length"]
    M["AtlasTxtNUMedMax"] = f"{100 * txt[txt['model'].isin(NONUNIF)].groupby(['dataset', 'model'])['abs'].median().max():.1f}"
    M["AtlasTxtNUMax"] = f"{100 * txt[txt['model'].isin(NONUNIF)]['abs'].max():.0f}"
    M["AtlasTxtExpOneMed"] = f"{100 * txt[txt['model'] == 'Exponential(1)']['abs'].median():.1f}"
    M["AtlasTxtExpOneMax"] = f"{100 * txt[txt['model'] == 'Exponential(1)']['abs'].max():.1f}"
    M["AtlasTxtLLMed"] = f"{100 * txt[txt['model'] == 'LogLinear']['abs'].median():.1f}"
    M["AtlasTxtLLMax"] = f"{100 * txt[txt['model'] == 'LogLinear']['abs'].max():.1f}"
    M["AtlasUnifMax"] = f"{100 * cross[cross['model'] == 'Uniform']['abs'].max():.0f}"
    M["AtlasUnifMedMax"] = f"{100 * cross[cross['model'] == 'Uniform'].groupby(['dataset', 'predictor'])['abs'].median().max():.0f}"
    medl = lng[lng["model"].isin(MULT)].groupby(["dataset", "model"])["abs"].median()
    M["AtlasLenMultMedLo"] = f"{100 * medl.min():.0f}"
    M["AtlasLenMultMedHi"] = f"{100 * medl.max():.0f}"
    M["AtlasLenMultMax"] = f"{100 * lng[lng['model'].isin(MULT)]['abs'].max():.0f}"
    M["AtlasLenLLMed"] = f"{100 * lng[lng['model'] == 'LogLinear'].groupby('dataset')['abs'].median().max():.1f}"
    M["AtlasLenLLMax"] = f"{100 * lng[lng['model'] == 'LogLinear']['abs'].max():.0f}"
    # in-sample against cross-fitted
    d = (ins.groupby(["dataset", "predictor", "model"])["abs"].median()
         - cross.groupby(["dataset", "predictor", "model"])["abs"].median()).abs()
    M["AtlasInCrossMax"] = f"{100 * d.max():.1f}"
    # quantile-matched thresholds
    qn = qmod[qmod["fit"] == "cross"]
    rn = cross[cross["policy"].isin(qn["policy"].unique())]
    M["AtlasQtlMedRaw"] = f"{100 * rn[rn['model'].isin(MULT) & (rn['predictor'] == 'length')]['abs'].median():.0f}"
    M["AtlasQtlMedQtl"] = f"{100 * qn[qn['model'].isin(MULT) & (qn['predictor'] == 'length')]['abs'].median():.0f}"
    # regret
    rgc = rg[rg["fit"] == "cross"]
    for menu in ("q19", "q99", "all"):
        for tr_ in ("raw", "quantile"):
            g = rgc[(rgc["menu"] == menu) & (rgc["transfer"] == tr_)]
            if len(g) == 0:
                continue
            key = "Reg" + {"q19": "Qnineteen", "q99": "Qninetynine", "all": "All"}[menu] + tr_.capitalize()
            M[key + "LL"] = f"{100 * g[g['model'] == 'LogLinear']['regret'].max():.1f}"
            M[key + "Mult"] = f"{100 * g[g['model'].isin(MULT)]['regret'].max():.1f}"
            M[key + "ExpOne"] = f"{100 * g[g['model'] == 'Exponential(1)']['regret'].max():.1f}"
            M[key + "NU"] = f"{100 * g[g['model'].isin(NONUNIF)]['regret'].max():.1f}"
            for pr_ in ("text", "length"):
                gp = g[g["predictor"] == pr_]
                M[key + "LL" + pr_.capitalize()] = f"{100 * gp[gp['model'] == 'LogLinear']['regret'].max():.1f}"
                M[key + "Mult" + pr_.capitalize()] = f"{100 * gp[gp['model'].isin(MULT)]['regret'].max():.1f}"
                M[key + "ExpOne" + pr_.capitalize()] = f"{100 * gp[gp['model'] == 'Exponential(1)']['regret'].max():.1f}"
    if rc is not None and len(rc):
        M["RegretCMax"] = f"{100 * rc[rc['model'].isin(NONUNIF)]['regret_C'].max():.1f}"
        M["RegretCUnif"] = f"{100 * rc[rc['model'] == 'Uniform']['regret_C'].max():.1f}"
    # spread of the eight policies at load 0.9 on the evaluation pairs
    sp9 = at[np.isclose(at["load"], 0.9) & (at["thr"] == "raw") & (at["fit"] == "cross")].groupby(
        ["dataset", "predictor", "model", "fold"])["mean_T"].agg(lambda v: 1 - v.min() / v.max()).groupby(
        ["dataset", "predictor", "model"]).mean()
    for ds in ("sharegpt", "alpaca"):
        M[f"LenSpreadEmp{ds.capitalize()}"] = f"{100 * sp9[(ds, 'length', 'empirical')]:.1f}"
        M[f"LenSpreadLL{ds.capitalize()}"] = f"{100 * sp9[(ds, 'length', 'LogLinear')]:.1f}"
    mm = [sp9[(ds, "length", m)] for ds in ("sharegpt", "alpaca") for m in MULT]
    M["LenSpreadMultLo"] = f"{100 * min(mm):.0f}"
    M["LenSpreadMultHi"] = f"{100 * max(mm):.0f}"
    # best model by held-out likelihood
    llc = fits[fits["fit"] == "cross"].groupby(["dataset", "predictor", "model"])["ll_eval"].mean().reset_index()
    best = llc.loc[llc.groupby(["dataset", "predictor"])["ll_eval"].idxmax()]
    M["AtlasBestLLAll"] = "yes" if (best["model"] == "LogLinear").all() else "no"
    for ds, pr in [("sharegpt", "text"), ("alpaca", "text"), ("sharegpt", "length"), ("alpaca", "length")]:
        f = fits[(fits["model"] == "LogLinear") & (fits["dataset"] == ds) & (fits["predictor"] == pr)
                 & (fits["fit"] == "in")]["params"].iloc[0]
        b = float(f.split("b=")[1].split(",")[0].rstrip(")"))
        M[f"LLb{ds.capitalize()}{pr.capitalize()}"] = f"{b:.2f}"
    emp = at[(at["model"] == "empirical") & (at["fit"] == "in")]
    for ds in ("sharegpt", "alpaca"):
        g = emp[(emp["dataset"] == ds) & (emp["predictor"] == "text") & np.isclose(emp["load"], 0.9)]
        best_ = g.loc[g["mean_T"].idxmin()]
        M[f"Emp{ds.capitalize()}Fifo"] = thousands(round(g["fifo_T"].iloc[0]))
        M[f"Emp{ds.capitalize()}Srpt"] = thousands(round(g["srpt_T"].iloc[0]))
        M[f"Emp{ds.capitalize()}Best"] = thousands(round(best_["mean_T"]))
        M[f"Emp{ds.capitalize()}BestName"] = tfmt(best_["policy"])
        gl = emp[(emp["dataset"] == ds) & (emp["predictor"] == "length") & np.isclose(emp["load"], 0.9)]
        M[f"Emp{ds.capitalize()}LenBest"] = thousands(round(gl["mean_T"].min()))
    pq_ = res / "e5_quadrature.csv"
    if pq_.exists():
        qd = pd.read_csv(pq_)
        w = qd.pivot_table(index=["dataset", "predictor", "model", "policy"], columns="ny", values="mean_T")
        M["AtlasQuadMax"] = sci((w[16] / w[48] - 1).abs().max())


# ---------------------------------------------------------------- predictors
def predictor_section(res, data, M):
    cands = ([pathlib.Path(data) / "predictor_metrics.csv"] if data else []) + [
        res.parent / "data" / "predictor_metrics.csv", res / "predictor_metrics.csv"]
    pm = next((c for c in cands if c.exists()), None)
    if pm is None:
        return
    pmd = pd.read_csv(pm)
    for _, r in pmd.iterrows():
        k = f"{r['dataset'].capitalize()}{r['predictor'].capitalize()}"
        M[f"Sp{k}"] = f"{r['spearman']:.2f}"
        M[f"Wtwo{k}"] = f"{100 * r['within_2x']:.0f}"
        M[f"Ntest{r['dataset'].capitalize()}"] = thousands(r["n_test"])
        M[f"Ntrain{r['dataset'].capitalize()}"] = thousands(r["n_train"])
        M[f"Med{r['dataset'].capitalize()}"] = f"{r['median_size']:.0f}"
        M[f"Mean{r['dataset'].capitalize()}"] = f"{r['mean_size']:.0f}"
        M[f"Scv{r['dataset'].capitalize()}"] = f"{r['scv_size']:.2f}"


# ------------------------------------------------------------------------ E6
def e6_section(res, out, M):
    p = res / "e6_case_study.csv"
    if not p.exists():
        return
    cs = pd.read_csv(p)
    ts = pd.read_csv(res / "e6_trace_stats.csv").iloc[0]
    M["TrN"] = thousands(ts["n_arrivals"])
    M["TrDur"] = f"{ts['duration_s'] / 60:.0f}"
    M["TrScv"] = f"{ts['interarrival_scv']:.2f}"
    M["TrIdc"] = f"{ts['idc_10']:.2f}"
    M["TrPeak"] = f"{ts['peak_ratio_300s']:.2f}"
    M["TrWindows"] = str(int(ts["windows_300s"]))
    for rho, w in ((0.6, "Six"), (0.8, "Eight"), (0.9, "Nine")):
        M[f"TrOver{w}"] = str(int(round(ts[f"frac_overload_300s_rho{rho}"] * ts["windows_300s"])))
    cs["po_rel"] = cs["poisson_sim"] / cs["predq"] - 1
    cs["st_rel"] = cs["steady_sim"] / cs["predq"] - 1
    cs["tr_rel"] = cs["trace_sim"] / cs["predq"] - 1
    cs["po_in"] = (cs["poisson_sim"] - cs["predq"]).abs() <= cs["poisson_hw95"]
    cs["st_in"] = (cs["steady_sim"] - cs["predq"]).abs() <= cs["steady_hw95"]
    M["CasePoIn"] = str(int(cs["po_in"].sum()))
    M["CaseStIn"] = str(int(cs["st_in"].sum()))
    M["CaseN"] = str(len(cs))
    M["CasePoMaxRel"] = pct(cs["po_rel"].abs().max())
    M["CaseStMaxRel"] = pct(cs["st_rel"].abs().max())
    for ld in sorted(cs["load"].unique()):
        g = cs[np.isclose(cs["load"], ld)]
        w = {0.6: "Six", 0.8: "Eight", 0.9: "Nine"}[round(ld, 1)]
        M[f"CaseTrLo{w}"] = pct(g["tr_rel"].min())
        M[f"CaseTrHi{w}"] = pct(g["tr_rel"].max())
        r = g["trace_sim"] / g["predq"]
        M[f"CaseTrRLo{w}"] = f"{r.min():.2g}" if r.min() < 10 else f"{r.min():.0f}"
        M[f"CaseTrRHi{w}"] = f"{r.max():.2g}" if r.max() < 10 else f"{r.max():.0f}"
        f = g[g["policy"] == "FIFO"].iloc[0]
        s = g[g["policy"] == "SPRPT"].iloc[0]
        M[f"GainSPRPTpq{w}"] = pct(1 - s["predq"] / f["predq"])
        M[f"GainSPRPTtr{w}"] = pct(1 - s["trace_sim"] / f["trace_sim"])
    M["CaseTstar"] = ", ".join(f"{t:.0f}" for t in cs.groupby("load")["T_star"].first())
    M["CaseCstar"] = ", ".join(f"{c:.2g}" for c in cs.groupby("load")["C_star"].first())
    rows = []
    for _, r in cs.iterrows():
        pol = re.sub(r"T=([0-9.]+)", lambda m_: f"T={float(m_.group(1)):.0f}", r["policy"])
        rows.append(f"{r['load']:g} & {pol} & {r['predq']:.1f} & {r['steady_sim']:.1f} $\\pm$ {r['steady_hw95']:.1f} & "
                    f"{r['poisson_sim']:.1f} $\\pm$ {r['poisson_hw95']:.1f} & "
                    f"{r['trace_sim']:.0f} $\\pm$ {r['trace_hw95']:.0f} \\\\")
    write(out, "tab_case_full.tex", rows)
    pp = res / "e6_pairs.csv"
    if pp.exists():
        pr = pd.read_csv(pp)
        pr["sig"] = pr["mean_diff"].abs() > pr["hw95"]
        pr["agree"] = np.sign(pr["mean_diff"]) == np.sign(pr["predq_diff"])
        ident = (pr["hw95"].abs() < 1e-6) & (pr["mean_diff"].abs() < 1e-6)    # e.g. SPRPT and LimPre(C=1)
        tr_, po = pr[(pr["arrivals"] == "trace") & ~ident], pr[(pr["arrivals"] == "poisson") & ~ident]
        M["CasePairsNStr"] = str(int((~tr_["sig"]).sum()))
        M["CasePairsNSpo"] = str(int((~po["sig"]).sum()))
        M["CaseReversals"] = str(int((tr_["sig"] & ~tr_["agree"]).sum()))
        M["CaseReversalsPo"] = str(int((po["sig"] & ~po["agree"]).sum()))
        r9 = pr[np.isclose(pr["load"], 0.9) & (pr["a"] == "PSPJF") & (pr["b"] == "SPRPT")]
        rt = r9[r9["arrivals"] == "trace"].iloc[0]
        g9 = cs[np.isclose(cs["load"], 0.9)].set_index("policy")
        M["PairPSPJFpq"] = f"{rt['predq_diff']:.0f}"
        M["PairPSPJFtr"] = f"{rt['mean_diff']:.0f}\\,$\\pm$\\,{rt['hw95']:.0f}"
        M["PairPSPJFpqRel"] = pct(g9.loc["PSPJF", "predq"] / g9.loc["SPRPT", "predq"] - 1)
        M["PairPSPJFtrRel"] = pct(g9.loc["PSPJF", "trace_sim"] / g9.loc["SPRPT", "trace_sim"] - 1)
        rows = []
        for _, r in tr_[~tr_["sig"] | ~tr_["agree"]].iterrows():
            rows.append(f"{r['load']:g} & {tfmt(r['a'], 3)} & {tfmt(r['b'], 3)} & {r['predq_diff']:+.1f} & "
                        f"{r['mean_diff']:+.1f} $\\pm$ {r['hw95']:.1f} \\\\")
        write(out, "tab_case_pairs.tex", rows)
    pn = res / "e6_native.csv"
    if pn.exists():
        nt = pd.read_csv(pn)
        M["NatSpearman"] = f"{nt['spearman'].iloc[0]:.3f}".replace("-", "$-$")
        M["NatMeanSize"] = f"{nt['mean_size'].iloc[0]:.0f}"
        r9 = nt[np.isclose(nt["load"], 0.9) & (nt["policy"] == "FIFO")].iloc[0]
        M["NatFIFOnative"] = thousands(round(r9["replay_native"]))
        M["NatFIFOres"] = f"{thousands(round(r9['replay_resampled']))}\\,$\\pm$\\,{thousands(round(r9['replay_resampled_hw95']))}"
        M["NatFIFOpq"] = thousands(round(r9["predq"]))
        M["NatFIFOpo"] = f"{thousands(round(r9['poisson_sim']))}\\,$\\pm$\\,{thousands(round(r9['poisson_hw95']))}"
        rows = []
        for _, r in nt.iterrows():
            rows.append(f"{r['load']:g} & {r['policy']} & {r['predq']:.0f} & {r['poisson_sim']:.0f} $\\pm$ {r['poisson_hw95']:.0f} & "
                        f"{r['replay_native']:.0f} & {r['replay_resampled']:.0f} $\\pm$ {r['replay_resampled_hw95']:.0f} \\\\")
        write(out, "tab_native.tex", rows)


if __name__ == "__main__":
    print(main(*sys.argv[1:4]))
