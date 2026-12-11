"""Generate every figure and table of the report from the CSV files in ``results/csv``.

Nothing is trained or simulated here: only aggregation, statistics and plotting.

Usage:
    python scripts/make_figures.py [--quick]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from te_rl.metrics import bootstrap_ci, holm, wilcoxon_less  # noqa: E402
from te_rl.utils import RESULTS_DIR  # noqa: E402

# ----------------------------------------------------------------------------- settings
DPI = 300
H_LOADS = (0.7, 0.9, 1.1)  # cells of the pre-registered hypotheses (with spikes)
H1_MARGIN = 0.10
ALPHA = 0.05
FOCUS_LOAD = 0.9
N_BOOT = 2000
TOPO_TITLES = {"toy6": "toy6 (6 nœuds)", "abilene10": "abilene10 (10 nœuds)"}
# Okabe-Ito colour-blind-safe palette
OI = [
    "#000000",
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    "#999999",
]
STYLE = {
    "SP": (OI[8], ":", "v"),
    "ECMP-K": (OI[0], "--", "s"),
    "ECMP-min": (OI[8], "--", "^"),
    "OSPF-InvCap": (OI[7], "--", "D"),
    "LP-static": (OI[4], "-.", "P"),
    "Greedy(t-1)": (OI[1], "-.", "X"),
    "LP(t-1)": (OI[2], "-.", "*"),
    "LP-oracle": (OI[3], "-", "o"),
    "AC-parts": (OI[6], "-", "o"),
    "AC-poids": (OI[6], "--", "o"),
    "SAC-parts": (OI[5], "-", "s"),
    "SAC-poids": (OI[5], "--", "s"),
    "TD3-parts": (OI[7], "-", "^"),
    "TD3-poids": (OI[7], "--", "^"),
    "AC-parts[long]": (OI[1], "-", "d"),
    "AC-poids[long]": (OI[1], "--", "d"),
}
BASELINE_ORDER = [
    "SP",
    "ECMP-K",
    "ECMP-min",
    "OSPF-InvCap",
    "LP-static",
    "Greedy(t-1)",
    "LP(t-1)",
    "LP-oracle",
]
AGENT_ORDER = [
    "AC-parts",
    "AC-poids",
    "AC-parts[long]",
    "AC-poids[long]",
    "SAC-parts",
    "SAC-poids",
    "TD3-parts",
    "TD3-poids",
]
CENTRAL_METHODS = [
    "SP",
    "ECMP-K",
    "OSPF-InvCap",
    "LP-static",
    "LP(t-1)",
    "LP-oracle",
    "AC-parts",
    "AC-parts[long]",
    "SAC-parts",
    "TD3-parts",
]
ABLATION_LABELS = {
    "ref": "référence (γ=0,9)",
    "gamma0": "γ = 0 (bandit)",
    "no_util": "sans utilisation t−1",
    "current": "demande courante d(t)",
    "smooth": "récompense lissée (LSE)",
    "churn": "pénalité de churn",
}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "savefig.bbox": "tight",
        "legend.fontsize": 7.5,
    }
)


class Ctx:
    def __init__(self, quick: bool) -> None:
        base = RESULTS_DIR / "quick" if quick else RESULTS_DIR
        self.csv = base / "csv"
        self.fig = base / "figures"
        self.tab = base / "tables"
        self.fig.mkdir(parents=True, exist_ok=True)
        self.tab.mkdir(parents=True, exist_ok=True)

    def read(self, name: str) -> pd.DataFrame | None:
        path = self.csv / name
        return pd.read_csv(path) if path.exists() else None

    def save_fig(self, fig: plt.Figure, name: str) -> None:
        fig.savefig(self.fig / f"{name}.png", dpi=DPI, metadata={"Software": None})
        fig.savefig(self.fig / f"{name}.pdf", metadata={"CreationDate": None, "Producer": None})
        plt.close(fig)

    def save_table(self, df: pd.DataFrame, name: str, title: str, note: str = "") -> None:
        df.to_csv(self.tab / f"{name}.csv", index=False)
        md = [f"### {title}", "", df.to_markdown(index=False)]
        if note:
            md += ["", note]
        (self.tab / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- data
def load_days(ctx: Ctx) -> pd.DataFrame:
    """Every per-day evaluation row (baselines + main agents), deterministic agent mode."""
    frames = [ctx.read("days_baselines.csv")]
    agents = ctx.read("days_agents_main.csv")
    if agents is not None:
        frames.append(agents)
    df = pd.concat([f for f in frames if f is not None], ignore_index=True)
    df["load"] = df["load"].round(2)
    if "eval_mode" not in df:
        df["eval_mode"] = np.nan
    df["seed"] = df.get("seed", pd.Series(np.nan, index=df.index)).fillna(-1).astype(int)
    return df


def det(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df.family == "baseline") | (df.eval_mode == "det")]


def matrix(df: pd.DataFrame, metric: str = "mean_mlu") -> np.ndarray:
    """(n_seeds, n_days) matrix of a metric for one method and one cell."""
    pivot = df.pivot_table(index="seed", columns="day", values=metric)
    return pivot.to_numpy()


def cell_summary(df: pd.DataFrame, metric: str = "mean_mlu") -> pd.DataFrame:
    rows = []
    for (topo, split, load, spiky, method), g in df.groupby(
        ["topo", "split", "load", "spiky", "method"]
    ):
        m = matrix(g, metric)
        mean, lo, hi = bootstrap_ci(m, n_boot=N_BOOT)
        rows.append(
            {
                "topo": topo,
                "split": split,
                "load": load,
                "spiky": spiky,
                "method": method,
                "mean": mean,
                "lo": lo,
                "hi": hi,
                "n_seeds": m.shape[0],
                "n_days": m.shape[1],
            }
        )
    return pd.DataFrame(rows)


def ordered(methods: list[str]) -> list[str]:
    order = BASELINE_ORDER + AGENT_ORDER
    return sorted(methods, key=lambda m: (order.index(m) if m in order else len(order), m))


def fmt_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


# ----------------------------------------------------------------------------- tables
def table_problem(ctx: Ctx) -> None:
    info = ctx.read("problem_info.csv")
    if info is None:
        return
    cols = {
        "topo": "Topologie",
        "nodes": "Nœuds",
        "links": "Liens",
        "arcs": "Arcs",
        "od_pairs": "Paires OD",
        "controlled_pairs": "Paires pilotées",
        "pairs_with_k_paths": "Paires avec K chemins",
        "controlled_share": "Part du volume",
        "dim_action_paths": "Dim. action A",
        "dim_action_weights": "Dim. action B",
        "cap_min": "Cap. min",
        "cap_max": "Cap. max",
    }
    t = info[list(cols)].rename(columns=cols)
    t["Part du volume"] = (100 * t["Part du volume"]).round(1).astype(str) + " %"
    ctx.save_table(t, "table_topologies", "Topologies et dimensions du problème")


def table_main(ctx: Ctx, summ: pd.DataFrame) -> None:
    test = summ[summ.split == "test"]
    for spiky, tag in ((True, "pics"), (False, "sans_pics")):
        rows = []
        for topo in TOPO_TITLES:
            sub = test[(test.topo == topo) & (test.spiky == spiky)]
            lp = sub[sub.method == "LP-oracle"].set_index("load")["mean"]
            for method in ordered(sub.method.unique().tolist()):
                r = {"Topologie": topo, "Méthode": method}
                for load, g in sub[sub.method == method].groupby("load"):
                    x = g.iloc[0]
                    r[f"MLU @ {load}"] = fmt_ci(x["mean"], x["lo"], x["hi"])
                    r[f"gap LP @ {load}"] = f"{100 * (x['mean'] / lp[load] - 1):+.1f} %"
                rows.append(r)
        df = pd.DataFrame(rows)
        mlu_cols = [c for c in df.columns if c.startswith("MLU")]
        gap_cols = [c for c in df.columns if c.startswith("gap")]
        title = (
            "Tableau principal : MLU moyenne sur le test "
            f"({'avec' if spiky else 'sans'} pics), moyenne [IC 95 %]"
        )
        note = (
            "IC 95 % par bootstrap hiérarchique (seeds puis jours) pour les agents, "
            "sur les jours pour les références. 30 jours de test par case ; agents : "
            "5 seeds, checkpoint retenu sur la validation, évaluation déterministe."
        )
        ctx.save_table(df[["Topologie", "Méthode", *mlu_cols]], f"table_main_{tag}", title, note)
        ctx.save_table(
            df[["Topologie", "Méthode", *gap_cols]],
            f"table_gap_{tag}",
            f"Écart relatif au LP oracle ({'avec' if spiky else 'sans'} pics)",
        )


def hypothesis_tests(ctx: Ctx, days: pd.DataFrame) -> None:
    test = det(days[(days.split == "test") & days.spiky])
    rows = []
    for hyp, ref, margin in (("H1", "ECMP-K", H1_MARGIN), ("H2", "LP-static", 0.0)):
        for topo in TOPO_TITLES:
            for load in H_LOADS:
                cell = test[(test.topo == topo) & (test.load == load)]
                ac = cell[cell.method == "AC-parts"]
                base = cell[cell.method == ref].sort_values("day")
                if ac.empty or base.empty:
                    continue
                m = matrix(ac)  # seeds x days
                x = m.mean(0)
                y = base["mean_mlu"].to_numpy()
                p = wilcoxon_less(x, (1 - margin) * y)
                seed_means = m.mean(1)
                rows.append(
                    {
                        "Hypothèse": hyp,
                        "Topologie": topo,
                        "Charge": load,
                        "Référence": ref,
                        "MLU AC-parts": round(float(x.mean()), 4),
                        "MLU réf.": round(float(y.mean()), 4),
                        "Réduction vs réf.": f"{100 * (1 - x.mean() / y.mean()):+.1f} %",
                        "Seeds < réf.": f"{int((seed_means < y.mean()).sum())}/{len(seed_means)}",
                        "p brute": p,
                    }
                )
    if not rows:
        return
    df = pd.DataFrame(rows)
    for hyp in df["Hypothèse"].unique():
        idx = df["Hypothèse"] == hyp
        df.loc[idx, "p Holm"] = holm(df.loc[idx, "p brute"].to_numpy())
    df["Verdict"] = np.where(
        (df["p Holm"] < ALPHA)
        & df["Seeds < réf."].map(lambda s: s.split("/")[0] == s.split("/")[1]),
        "H1/H2 soutenue",
        "non soutenue",
    )
    df["Verdict"] = [
        v.replace("H1/H2", h) for v, h in zip(df["Verdict"], df["Hypothèse"], strict=True)
    ]
    df["p brute"] = df["p brute"].map(lambda v: f"{v:.2e}")
    df["p Holm"] = df["p Holm"].map(lambda v: f"{v:.2e}")
    ctx.save_table(
        df,
        "table_hypotheses",
        "Tests des hypothèses pré-enregistrées (test, avec pics)",
        "Wilcoxon signé apparié unilatéral sur les 30 jours (AC moyenné sur 5 seeds) ; "
        "H1 : MLU_AC < 0,9 × MLU_ECMP-K ; H2 : MLU_AC < MLU_LP-static ; Holm sur 6 "
        "tests par hypothèse ; robustesse : chaque seed sous la référence.",
    )


def exploratory_tests(ctx: Ctx, days: pd.DataFrame) -> None:
    test = det(days[(days.split == "test") & days.spiky])
    rows = []
    comparisons = [
        ("AC-parts", "LP(t-1)"),
        ("AC-parts", "Greedy(t-1)"),
        ("AC-parts[long]", "LP-static"),
        ("AC-parts[long]", "LP(t-1)"),
        ("SAC-parts", "AC-parts"),
        ("TD3-parts", "AC-parts"),
        ("AC-parts", "AC-poids"),
        ("SAC-parts", "LP-static"),
    ]
    for a, b in comparisons:
        for topo in TOPO_TITLES:
            for load in H_LOADS:
                cell = test[(test.topo == topo) & (test.load == load)]
                ga, gb = cell[cell.method == a], cell[cell.method == b]
                if ga.empty or gb.empty:
                    continue
                xa, xb = matrix(ga).mean(0), matrix(gb).mean(0)
                rows.append(
                    {
                        "Comparaison": f"{a} < {b}",
                        "Topologie": topo,
                        "Charge": load,
                        "MLU A": round(float(xa.mean()), 4),
                        "MLU B": round(float(xb.mean()), 4),
                        "Écart A/B": f"{100 * (xa.mean() / xb.mean() - 1):+.1f} %",
                        "p (unilatéral)": wilcoxon_less(xa, xb),
                    }
                )
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["p Holm"] = holm(df["p (unilatéral)"].to_numpy())
    for c in ("p (unilatéral)", "p Holm"):
        df[c] = df[c].map(lambda v: f"{v:.2e}")
    ctx.save_table(
        df,
        "table_exploratory",
        "Comparaisons exploratoires (test, avec pics)",
        "Wilcoxon apparié sur les jours ; Holm sur l'ensemble de la famille. Analyses "
        "non pré-enregistrées : à lire comme indicatives.",
    )


def table_secondary(ctx: Ctx, days: pd.DataFrame) -> None:
    test = det(days[(days.split == "test") & days.spiky & (days.load == FOCUS_LOAD)])
    spikes = pd.concat(
        [
            f
            for f in (ctx.read("spikes_baselines.csv"), ctx.read("spikes_agents_main.csv"))
            if f is not None
        ]
    )
    spikes["load"] = spikes["load"].round(2)
    if "eval_mode" in spikes:
        spikes = spikes[(spikes.family == "baseline") | (spikes.eval_mode == "det")]
    spikes = spikes[(spikes.split == "test") & (spikes.load == FOCUS_LOAD) & spikes.impacting]
    rows = []
    for topo in TOPO_TITLES:
        t = test[test.topo == topo]
        for method in ordered(t.method.unique().tolist()):
            g = t[t.method == method]
            s = spikes[(spikes.topo == topo) & (spikes.method == method)]
            rows.append(
                {
                    "Topologie": topo,
                    "Méthode": method,
                    "MLU moy.": round(g.mean_mlu.mean(), 3),
                    "MLU p95": round(g.p95_mlu.mean(), 3),
                    "MLU pointe": round(g.peak_mlu.mean(), 3),
                    "Pas en surcharge": f"{100 * g.frac_overload.mean():.1f} %",
                    "Trafic hors capacité": f"{100 * g.overflow.mean():.2f} %",
                    "Réaction médiane (pas)": s.reaction_steps.median() if len(s) else np.nan,
                    "Pics résorbés": f"{100 * s.resolved.mean():.0f} %" if len(s) else "",
                    "Churn ‖Δx‖₁": round(g.churn.mean(), 4),
                }
            )
    ctx.save_table(
        pd.DataFrame(rows),
        "table_secondary",
        f"Métriques secondaires (test, charge {FOCUS_LOAD}, avec pics)",
        "Réaction : pas entre le début d'un pic « impactant » et le premier pas où "
        "MLU ≤ 1,1 × MLU du LP oracle (censuré à la durée du pic). Churn : variation "
        "L1 moyenne des parts entre deux pas. Agents : moyenne sur les 5 seeds.",
    )


def table_forms_and_modes(ctx: Ctx) -> None:
    agents = ctx.read("days_agents_main.csv")
    if agents is None:
        return
    agents["load"] = agents["load"].round(2)
    a = agents[(agents.split == "test") & agents.spiky & agents.load.isin(H_LOADS)]
    rows = []
    for (topo, algo, form, variant), g in a.groupby(["topo", "algo", "form", "variant"]):
        r = {
            "Topologie": topo,
            "Algo": algo.upper() + ("-long" if variant == "long" else ""),
            "Forme": "A (parts)" if form == "paths" else "B (poids)",
        }
        for mode, label in (
            ("det", "déterministe"),
            ("stoch", "stochastique"),
            ("det-strict", "OSPF strict"),
        ):
            gm = g[g.eval_mode == mode]
            if len(gm):
                r[f"MLU {label}"] = round(gm.mean_mlu.mean(), 3)
                r[f"churn {label}"] = round(gm.churn.mean(), 4)
        rows.append(r)
    ctx.save_table(
        pd.DataFrame(rows),
        "table_forms_modes",
        "Formes d'action et modes d'évaluation (test, avec pics, charges 0,7 à 1,1)",
        "Moyenne sur 5 seeds et 90 jours. « OSPF strict » : mêmes poids appris, "
        "trafic réparti également entre les chemins de coût minimal.",
    )


def table_budget(ctx: Ctx) -> None:
    runs = ctx.read("runs_main.csv")
    if runs is None:
        return
    rows = []
    for (topo, method), g in runs.groupby(["topo", "method"]):
        rows.append(
            {
                "Topologie": topo,
                "Méthode": method,
                "Pas d'env.": int(g.env_steps.mean()),
                "Mises à jour": int(g.updates.mean()),
                "Temps mur (s)": f"{g.wall_s.mean():.0f} ± {g.wall_s.std():.0f}",
                "Temps CPU (s)": f"{g.cpu_s.mean():.0f}",
                "Meilleure MLU val.": f"{g.best_val_mlu.mean():.4f} ± {g.best_val_mlu.std():.4f}",
                "Pas du meilleur ckpt": int(g.best_step.mean()),
            }
        )
    df = pd.DataFrame(rows)
    order = ordered(df["Méthode"].unique().tolist())
    df = df.sort_values(
        ["Topologie", "Méthode"], key=lambda s: s.map(order.index) if s.name == "Méthode" else s
    )
    ctx.save_table(
        df,
        "table_budget",
        "Budget d'entraînement et coût CPU (5 seeds)",
        "Un seul thread PyTorch par run ; 14 runs en parallèle sur la machine.",
    )


def table_hyperparams(ctx: Ctx) -> None:
    hp = ctx.read("hyperparams_main.csv")
    if hp is not None:
        ctx.save_table(hp, "table_hyperparams", "Hyperparamètres utilisés (grille principale)")
    search = ctx.read("runs_hpsearch.csv")
    if search is not None:
        g = search.groupby(["algo", "variant"]).best_val_mlu.agg(["mean", "std"]).reset_index()
        g.columns = ["Algo", "Réglage", "MLU val. moyenne", "écart-type"]
        g = g.round(4).sort_values(["Algo", "MLU val. moyenne"])
        ctx.save_table(
            g,
            "table_hpsearch",
            "Recherche d'hyperparamètres (validation, toy6, seeds 100-101)",
            "AC : 150 000 pas ; SAC/TD3 : 50 000 pas. Réglage retenu : le meilleur.",
        )


def table_timing(ctx: Ctx) -> None:
    lp = ctx.read("timing_lp.csv")
    ag = ctx.read("timing_agents_main.csv")
    rows = []
    if lp is not None:
        for _, r in lp.iterrows():
            rows.append(
                {
                    "Topologie": r.topo,
                    "Méthode": "LP (1 étape)",
                    "médiane (ms)": round(r.lp1_median_ms, 3),
                    "p95 (ms)": round(r.lp1_p95_ms, 3),
                }
            )
            rows.append(
                {
                    "Topologie": r.topo,
                    "Méthode": "LP (2 étapes)",
                    "médiane (ms)": round(r.lp2_median_ms, 3),
                    "p95 (ms)": round(r.lp2_p95_ms, 3),
                }
            )
    if ag is not None:
        ag["label"] = (
            ag.algo.str.upper() + "-" + ag.form.map({"paths": "parts", "weights": "poids"})
        )
        ag.loc[ag.variant == "long", "label"] += "[long]"
        for (topo, label), g in ag.groupby(["topo", "label"]):
            rows.append(
                {
                    "Topologie": topo,
                    "Méthode": f"inférence {label}",
                    "médiane (ms)": round(g.infer_median_ms.mean(), 3),
                    "p95 (ms)": round(g.infer_p95_ms.mean(), 3),
                }
            )
    if rows:
        ctx.save_table(
            pd.DataFrame(rows),
            "table_timing",
            "Temps de calcul d'une décision de routage (1 thread)",
            "Inférence : normalisation + réseau + transformation en parts ; LP : "
            "construction + résolution HiGHS.",
        )


def table_mcf(ctx: Ctx) -> None:
    m = ctx.read("mcf_gap.csv")
    if m is None:
        return
    g = m.groupby("topo")[["mcf_mlu", "path_lp_mlu"]].mean().reset_index()
    g["Coût de la restriction à K chemins"] = (100 * (g.path_lp_mlu / g.mcf_mlu - 1)).map(
        lambda v: f"{v:+.1f} %"
    )
    g.columns = [
        "Topologie",
        "MLU flot multi-commodités",
        "MLU LP sur K chemins",
        "Coût de la restriction à K chemins",
    ]
    ctx.save_table(
        g.round(4),
        "table_mcf",
        "Optimum global contre optimum sur chemins candidats",
        "Sous-échantillon : 3 jours par case, un pas sur 8.",
    )


def table_ood_failure(ctx: Ctx, days: pd.DataFrame) -> None:
    ood = det(days[days.split == "ood"])
    if len(ood):
        rows = []
        for (topo, load, spiky), g in ood.groupby(["topo", "load", "spiky"]):
            for method in ordered(g.method.unique().tolist()):
                gm = g[g.method == method]
                rows.append(
                    {
                        "Topologie": topo,
                        "Charge nominale": load,
                        "Pics": "forts" if spiky else "non",
                        "Méthode": method,
                        "MLU": round(gm.mean_mlu.mean(), 3),
                        "gap LP": f"{gm.gap_pct.mean():+.1f} %",
                    }
                )
        df = pd.DataFrame(rows)
        wide = df.pivot_table(
            index=["Topologie", "Méthode"], columns=["Charge nominale", "Pics"], values="MLU"
        ).reset_index()
        wide.columns = [
            " ".join(str(c) for c in col).strip() if isinstance(col, tuple) else col
            for col in wide.columns
        ]
        ctx.save_table(
            wide.round(3),
            "table_ood",
            "Test hors distribution (autre matrice de gravité, pics ×5–6) : MLU moyenne",
            "Agents non réentraînés ; charge « nominale » = échelle calibrée sur la "
            "matrice nominale (la MLU réelle de l'ECMP est donc différente).",
        )
    fail = ctx.read("days_failure.csv")
    if fail is not None:
        if "eval_mode" in fail:
            fail = fail[(fail.family == "baseline") | (fail.eval_mode == "det")]
        rows = []
        for (topo, link), g in fail.groupby(["topo", "failed_link"]):
            for method in ordered(g.method.unique().tolist()):
                gm = g[g.method == method]
                rows.append(
                    {
                        "Topologie": topo,
                        "Lien en panne": link,
                        "Méthode": method,
                        "MLU": round(gm.mean_mlu.mean(), 3),
                        "gap LP (réseau dégradé)": f"{gm.gap_pct.mean():+.1f} %",
                    }
                )
        ctx.save_table(
            pd.DataFrame(rows),
            "table_failure",
            "Panne d'un lien à l'évaluation (test, charges 0,7 et 0,9, avec pics)",
            "Lien choisi par une règle fixe (le plus utilisé par l'ECMP-K à 0,7). "
            "Pas de réentraînement ; les chemins coupés sont masqués.",
        )


def table_diagnostic(ctx: Ctx, days: pd.DataFrame) -> None:
    """Post-hoc diagnostic: softmax temperature of the hand-written AC (exploratory)."""
    diag = ctx.read("days_agents_diagnostic.csv")
    if diag is None:
        return
    d = pd.concat([det(days), diag[diag.eval_mode == "det"]], ignore_index=True)
    d["load"] = d["load"].round(2)
    d = d[(d.split == "test") & d.spiky & d.load.isin(H_LOADS)]
    methods = [
        "AC-parts",
        "AC-parts[tau1]",
        "AC-parts[long]",
        "AC-parts[tau1_long]",
        "SAC-parts",
        "LP-static",
        "LP(t-1)",
        "LP-oracle",
    ]
    rows = []
    for topo in TOPO_TITLES:
        for method in methods:
            g = d[(d.topo == topo) & (d.method == method)]
            if g.empty:
                continue
            rows.append(
                {
                    "Topologie": topo,
                    "Méthode": method,
                    "MLU moy.": round(g.mean_mlu.mean(), 3),
                    "Part du chemin principal": round(g.max_share.mean(), 3),
                    "Churn ‖Δx‖₁": round(g.churn.mean(), 4),
                }
            )
    ctx.save_table(
        pd.DataFrame(rows),
        "table_diagnostic",
        "Diagnostic post-hoc : température du softmax de l'AC (τ = 3 contre τ = 1)",
        "Expérience ajoutée après observation des résultats (exploratoire, non "
        "pré-enregistrée). Test, avec pics, charges 0,7 à 1,1 ; 5 seeds. "
        "« Part du chemin principal » : moyenne de max_k x_pk (1 = un seul chemin).",
    )


def table_ablations(ctx: Ctx) -> pd.DataFrame | None:
    ab = ctx.read("days_agents_ablations.csv")
    if ab is None:
        return None
    ab["load"] = ab["load"].round(2)
    ab = ab[(ab.split == "test") & ab.spiky & ab.load.isin(H_LOADS) & (ab.eval_mode == "det")]
    spikes = ctx.read("spikes_agents_ablations.csv")
    ref = ab[ab.variant == "ref"]
    ref_days = ref.groupby(["load", "day"]).mean_mlu.mean()
    rows, pvals = [], []
    for variant in ABLATION_LABELS:
        g = ab[ab.variant == variant]
        if g.empty:
            continue
        per_seed_day = g.pivot_table(index="seed", columns=["load", "day"], values="mean_mlu")
        mean, lo, hi = bootstrap_ci(per_seed_day.to_numpy(), n_boot=N_BOOT)
        x = g.groupby(["load", "day"]).mean_mlu.mean()
        p = np.nan
        if variant != "ref":
            from scipy import stats

            p = float(stats.wilcoxon(x.to_numpy() - ref_days.loc[x.index].to_numpy()).pvalue)
            pvals.append(p)
        react = np.nan
        if spikes is not None:
            s = spikes[(spikes.variant == variant) & spikes.impacting & (spikes.split == "test")]
            react = s.reaction_steps.mean() if len(s) else np.nan
        rows.append(
            {
                "Variante": ABLATION_LABELS[variant],
                "variant": variant,
                "MLU moy. [IC 95 %]": fmt_ci(mean, lo, hi),
                "mean": mean,
                "lo": lo,
                "hi": hi,
                "Δ vs réf.": f"{100 * (x.mean() / ref_days.mean() - 1):+.1f} %",
                "p (bilatéral)": p,
                "Réaction moy. (pas)": round(react, 2),
                "Churn": round(g.churn.mean(), 4),
            }
        )
    df = pd.DataFrame(rows)
    mask = df.variant != "ref"
    df.loc[mask, "p Holm"] = holm(df.loc[mask, "p (bilatéral)"].to_numpy())
    out = df.drop(columns=["variant", "mean", "lo", "hi"]).copy()
    for c in ("p (bilatéral)", "p Holm"):
        out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.2e}")
    ctx.save_table(
        out,
        "table_ablations",
        "Ablations de l'AC maison (abilene10, forme A, 600 000 pas, test avec pics, "
        "charges 0,7 à 1,1)",
        "Wilcoxon bilatéral apparié (jours × charges, moyenne sur 5 seeds) contre la "
        "référence au même budget ; Holm sur les 5 variantes. Réaction moyenne sur les "
        "pics impactants (censurée à la durée du pic).",
    )
    return df


# ----------------------------------------------------------------------------- figures
def fig_learning_curves(ctx: Ctx) -> None:
    lc = ctx.read("learning_curves_main.csv")
    if lc is None:
        return
    for long_variant, name in ((False, "learning_curves"), (True, "learning_curves_long")):
        sub = lc[(lc.variant == "long") == long_variant]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
        for ax, topo in zip(axes, TOPO_TITLES, strict=True):
            t = sub[sub.topo == topo].copy()
            if long_variant:  # log axis: the step-0 evaluation cannot be drawn
                t = t[t.env_steps > 0]
            t["idx"] = t.groupby("run").cumcount()
            for method in ordered(t.method.unique().tolist()):
                g = t[t.method == method].groupby("idx")
                x = g.env_steps.mean()
                mu = g.val_mean_mlu.mean()
                n = g.val_mean_mlu.count()
                half = 1.96 * g.val_mean_mlu.std().fillna(0) / np.sqrt(n)
                c, ls, _ = STYLE.get(method, (OI[0], "-", "o"))
                ax.plot(x, mu, color=c, ls=ls, lw=1.4, label=method)
                ax.fill_between(x, mu - half, mu + half, color=c, alpha=0.15, lw=0)
            ax.set_title(TOPO_TITLES[topo])
            ax.set_xlabel(
                "pas d'environnement (milliers)" if not long_variant else "pas d'environnement"
            )
            if not long_variant:
                ax.xaxis.set_major_formatter(
                    matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}")
                )
            ax.set_ylabel("MLU moyenne en validation")
            if long_variant:
                ax.set_xscale("log")
        axes[0].legend(ncol=2)
        fig.suptitle("Courbes d'apprentissage (moyenne sur 5 seeds ± IC 95 %)", y=1.04)
        ctx.save_fig(fig, name)


def fig_central(ctx: Ctx, summ: pd.DataFrame) -> None:
    test = summ[(summ.split == "test") & summ.spiky]
    if test.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=True)
    for col, topo in enumerate(TOPO_TITLES):
        t = test[test.topo == topo]
        lp = t[t.method == "LP-oracle"].set_index("load")["mean"]
        for method in [m for m in CENTRAL_METHODS if m in t.method.unique()]:
            g = t[t.method == method].sort_values("load")
            c, ls, mk = STYLE.get(method, (OI[0], "-", "o"))
            yerr = [g["mean"] - g["lo"], g["hi"] - g["mean"]]
            axes[0, col].errorbar(
                g.load,
                g["mean"],
                yerr=yerr,
                color=c,
                ls=ls,
                marker=mk,
                ms=4,
                lw=1.3,
                capsize=2,
                label=method,
            )
            gap = 100 * (g["mean"].to_numpy() / lp.loc[g.load].to_numpy() - 1)
            axes[1, col].plot(g.load, gap, color=c, ls=ls, marker=mk, ms=4, lw=1.3)
        axes[0, col].axhline(1.0, color="grey", lw=0.8)
        axes[0, col].set_title(TOPO_TITLES[topo])
        axes[0, col].set_ylabel("MLU moyenne (test, avec pics)")
        axes[1, col].set_ylabel("écart au LP oracle (%)")
        axes[1, col].set_xlabel("niveau de charge (MLU moyenne visée de l'ECMP-K)")
        axes[1, col].set_yscale("symlog", linthresh=10)
        axes[1, col].set_ylim(bottom=-1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Figure centrale : MLU et écart à l'optimum selon la charge")
    ctx.save_fig(fig, "central_mlu_vs_load")


def _spikes_of(ts: pd.DataFrame, topo: str) -> pd.DataFrame:
    return ts[(ts.topo == topo) & (ts.method == "_spike")]


def fig_timeseries(ctx: Ctx) -> None:
    tb = ctx.read("timeseries_baselines.csv")
    ta = ctx.read("timeseries_agents_main.csv")
    if tb is None:
        return
    ts = pd.concat([tb, ta]) if ta is not None else tb
    methods = ["SP", "ECMP-K", "LP-static", "LP(t-1)", "LP-oracle", "AC-parts", "SAC-parts"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, topo in zip(axes, TOPO_TITLES, strict=True):
        for _, ev in _spikes_of(ts, topo).iterrows():
            ax.axvspan(ev.start / 4, ev.end / 4, color="red", alpha=0.12, lw=0)
        for method in methods:
            g = ts[(ts.topo == topo) & (ts.method == method)].sort_values("step")
            if g.empty:
                continue
            c, ls, _ = STYLE[method]
            ax.plot(
                g.step / 4,
                g.mlu,
                color=c,
                ls=ls,
                lw=1.3,
                label=method + (" (seed 0)" if method in AGENT_ORDER else ""),
            )
        ax.set_ylabel("MLU")
        ax.set_title(f"{TOPO_TITLES[topo]} : journée de test (charge {FOCUS_LOAD}, pics en rouge)")
    axes[-1].set_xlabel("heure de la journée (h)")
    axes[0].legend(ncol=4)
    ctx.save_fig(fig, "timeseries_day")


def fig_heatmap(ctx: Ctx) -> None:
    ub = ctx.read("util_day_baselines.csv")
    ua = ctx.read("util_day_agents_main.csv")
    if ub is None:
        return
    util = pd.concat([ub, ua]) if ua is not None else ub
    methods = ["ECMP-K", "AC-parts", "LP-oracle"]
    for topo in TOPO_TITLES:
        arcs = ctx.read(f"topology_arcs_{topo}.csv")
        u = util[util.topo == topo]
        present = [m for m in methods if m in u.method.unique()]
        fig, axes = plt.subplots(1, len(present), figsize=(3.4 * len(present), 4.6), sharey=True)
        axes = np.atleast_1d(axes)
        vmax = min(1.5, u.util.max())
        for ax, method in zip(axes, present, strict=True):
            m = u[u.method == method].pivot_table(index="arc", columns="step", values="util")
            im = ax.imshow(
                m.to_numpy(),
                aspect="auto",
                cmap="magma",
                vmin=0,
                vmax=vmax,
                extent=[0, 24, len(m) - 0.5, -0.5],
            )
            ax.set_title(method)
            ax.set_xlabel("heure (h)")
            ax.grid(False)
        labels = [f"{r.u}→{r.v} ({r.capacity:.0f})" for r in arcs.itertuples()]
        axes[0].set_yticks(range(len(labels)))
        axes[0].set_yticklabels(labels, fontsize=5)
        axes[0].set_ylabel("arc (capacité)")
        fig.colorbar(im, ax=axes, label="utilisation du lien", shrink=0.8)
        fig.suptitle(f"Utilisation des liens sur la journée type — {TOPO_TITLES[topo]}")
        ctx.save_fig(fig, f"heatmap_util_{topo}")


def fig_network(ctx: Ctx) -> None:
    ub = ctx.read("util_day_baselines.csv")
    ua = ctx.read("util_day_agents_main.csv")
    tb = ctx.read("timeseries_baselines.csv")
    if ub is None or tb is None:
        return
    util = pd.concat([ub, ua]) if ua is not None else ub
    methods = [m for m in ("ECMP-K", "AC-parts", "LP-oracle") if m in util.method.unique()]
    for topo in TOPO_TITLES:
        nodes = ctx.read(f"topology_nodes_{topo}.csv")
        arcs = ctx.read(f"topology_arcs_{topo}.csv")
        ecmp = tb[(tb.topo == topo) & (tb.method == "ECMP-K")]
        step = int(ecmp.loc[ecmp.mlu.idxmax(), "step"])
        pos = {r.node: (r.x, r.y) for r in nodes.itertuples()}
        fig, axes = plt.subplots(1, len(methods), figsize=(3.6 * len(methods), 3.6))
        axes = np.atleast_1d(axes)
        cmap = plt.get_cmap("magma_r")
        norm = matplotlib.colors.Normalize(0, 1.2)
        for ax, method in zip(axes, methods, strict=True):
            u = util[(util.topo == topo) & (util.method == method) & (util.step == step)]
            u = u.set_index("arc").util
            g = nx.Graph()
            for r in arcs.itertuples():
                key = tuple(sorted((r.u, r.v)))
                val = max(u.get(r.arc, 0.0), g.edges[key]["util"] if g.has_edge(*key) else 0.0)
                g.add_edge(*key, util=val, cap=r.capacity)
            edges = list(g.edges)
            nx.draw_networkx_edges(
                g,
                pos,
                ax=ax,
                edgelist=edges,
                edge_color=[cmap(norm(g.edges[e]["util"])) for e in edges],
                width=[1 + g.edges[e]["cap"] / 8 for e in edges],
            )
            nx.draw_networkx_nodes(
                g, pos, ax=ax, node_size=420, node_color="white", edgecolors="black"
            )
            nx.draw_networkx_labels(g, pos, ax=ax, font_size=5)
            ax.margins(0.12)
            ax.set_title(f"{method} (MLU {u.max():.2f})")
            ax.axis("off")
        fig.colorbar(
            matplotlib.cm.ScalarMappable(norm, cmap),
            ax=axes,
            shrink=0.8,
            label="utilisation (max des 2 sens)",
        )
        fig.suptitle(
            f"{TOPO_TITLES[topo]}, pas le plus chargé de la journée type ({step / 4:.2f} h) ;"
            " épaisseur ∝ capacité",
            y=1.04,
        )
        ctx.save_fig(fig, f"network_util_{topo}")


def fig_splits(ctx: Ctx) -> None:
    sp = ctx.read("splits_agents_main.csv")
    tb = ctx.read("timeseries_baselines.csv")
    if sp is None or tb is None:
        return
    methods = [m for m in ("AC-parts", "SAC-parts", "LP-oracle") if m in sp.method.unique()]
    fig, axes = plt.subplots(
        2, len(methods), figsize=(3.3 * len(methods), 5.4), sharey=True, squeeze=False
    )
    fig.subplots_adjust(hspace=0.35)
    for row, topo in enumerate(TOPO_TITLES):
        s = sp[sp.topo == topo]
        pair = s.pair.iloc[0] if len(s) else ""
        spikes = _spikes_of(tb, topo)
        for col, method in enumerate(methods):
            ax = axes[row, col]
            g = s[(s.method == method) & (s.pair == pair)]
            for _, ev in spikes.iterrows():
                ax.axvspan(ev.start / 4, ev.end / 4, color="red", alpha=0.12, lw=0)
            for k, gk in g.groupby("path"):
                ax.plot(
                    gk.step / 4,
                    gk.split,
                    color=OI[[5, 6, 3][int(k)]],
                    lw=1.2,
                    label=f"chemin {int(k) + 1}",
                )
            ax.set_title(f"{method} — {pair}", fontsize=8)
            ax.set_ylim(-0.02, 1.02)
            if col == 0:
                ax.set_ylabel(f"{topo}\npart du trafic")
            if row == 1:
                ax.set_xlabel("heure (h)")
    axes[0, 0].legend()
    fig.suptitle("Parts apprises sur une paire touchée par un pic (journée type, seed 0)")
    ctx.save_fig(fig, "splits_spike")


def fig_reaction(ctx: Ctx) -> None:
    spikes = pd.concat(
        [
            f
            for f in (ctx.read("spikes_baselines.csv"), ctx.read("spikes_agents_main.csv"))
            if f is not None
        ]
    )
    if "eval_mode" in spikes:
        spikes = spikes[(spikes.family == "baseline") | (spikes.eval_mode == "det")]
    spikes = spikes[(spikes.split == "test") & spikes.impacting]
    methods = [
        m
        for m in [
            "ECMP-K",
            "OSPF-InvCap",
            "LP-static",
            "Greedy(t-1)",
            "LP(t-1)",
            "AC-parts",
            "AC-parts[long]",
            "SAC-parts",
            "TD3-parts",
            "AC-poids",
        ]
        if m in spikes.method.unique()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, topo in zip(axes, TOPO_TITLES, strict=True):
        s = spikes[spikes.topo == topo]
        mean = [s[s.method == m].reaction_steps.mean() for m in methods]
        resolved = [s[s.method == m].resolved.mean() for m in methods]
        colors = [STYLE.get(m, (OI[0],))[0] for m in methods]
        bars = ax.bar(range(len(methods)), mean, color=colors, edgecolor="black", lw=0.5)
        for b, r in zip(bars, resolved, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.05,
                f"{100 * r:.0f}%",
                ha="center",
                fontsize=6.5,
            )
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=60, ha="right")
        ax.set_title(TOPO_TITLES[topo])
        ax.set_ylabel("temps de réaction moyen (pas de 15 min)")
    fig.suptitle(
        "Réaction aux pics impactants, test, toutes charges (censurée à la durée du pic)\n"
        "étiquette = % de pics résorbés",
        y=1.06,
    )
    ctx.save_fig(fig, "reaction_time")


def fig_ablations(ctx: Ctx, df: pd.DataFrame | None) -> None:
    if df is None or df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    y = np.arange(len(df))
    ax.errorbar(
        df["mean"],
        y,
        xerr=[df["mean"] - df["lo"], df["hi"] - df["mean"]],
        fmt="o",
        color=OI[6],
        capsize=3,
    )
    ax.axvline(df.loc[df.variant == "ref", "mean"].iloc[0], color="grey", ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(df["Variante"])
    ax.invert_yaxis()
    ax.set_xlabel("MLU moyenne (test, avec pics, charges 0,7–1,1) [IC 95 %]")
    ax.set_title("Ablations — AC maison, abilene10, forme A")
    ctx.save_fig(fig, "ablations")


def fig_timing(ctx: Ctx) -> None:
    tab = ctx.tab / "table_timing.csv"
    if not tab.exists():
        return
    t = pd.read_csv(tab)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
    for ax, topo in zip(axes, TOPO_TITLES, strict=True):
        g = t[t.Topologie == topo]
        colors = [OI[3] if m.startswith("LP") else OI[6] for m in g["Méthode"]]
        ax.barh(
            g["Méthode"],
            g["médiane (ms)"],
            color=colors,
            edgecolor="black",
            lw=0.5,
            xerr=[np.zeros(len(g)), g["p95 (ms)"] - g["médiane (ms)"]],
        )
        ax.set_xscale("log")
        ax.set_xlabel("temps par décision (ms, échelle log ; barre = médiane, trait = p95)")
        ax.set_title(TOPO_TITLES[topo])
    ctx.save_fig(fig, "timing")


def fig_forms(ctx: Ctx) -> None:
    tab = ctx.tab / "table_forms_modes.csv"
    if not tab.exists():
        return
    t = pd.read_csv(tab)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    for ax, topo in zip(axes, TOPO_TITLES, strict=True):
        g = t[t.Topologie == topo]
        algos = list(dict.fromkeys(g.Algo))
        width = 0.27
        for i, (col, label, color) in enumerate(
            (
                ("MLU déterministe", "A (parts)", OI[5]),
                ("MLU déterministe", "B (poids, softmin)", OI[1]),
                ("MLU OSPF strict", "B (poids, OSPF strict)", OI[8]),
            )
        ):
            form = "A (parts)" if label.startswith("A") else "B (poids)"
            vals = [
                g[(g.Algo == a) & (g.Forme == form)][col].mean() if col in g else np.nan
                for a in algos
            ]
            ax.bar(
                np.arange(len(algos)) + (i - 1) * width,
                vals,
                width,
                label=label,
                color=color,
                edgecolor="black",
                lw=0.5,
            )
        ax.set_xticks(range(len(algos)))
        ax.set_xticklabels(algos)
        ax.set_ylabel("MLU moyenne (test, pics, 0,7–1,1)")
        ax.set_title(TOPO_TITLES[topo])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Forme d'action A (parts par chemin) contre B (poids des liens)", y=1.04)
    ctx.save_fig(fig, "action_forms")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    ctx = Ctx(args.quick)
    days = load_days(ctx)
    summ = cell_summary(det(days))
    summ.to_csv(ctx.tab / "summary_cells.csv", index=False)
    table_problem(ctx)
    table_main(ctx, summ)
    hypothesis_tests(ctx, days)
    exploratory_tests(ctx, days)
    table_secondary(ctx, days)
    table_forms_and_modes(ctx)
    table_budget(ctx)
    table_hyperparams(ctx)
    table_timing(ctx)
    table_mcf(ctx)
    table_ood_failure(ctx, days)
    abl = table_ablations(ctx)
    table_diagnostic(ctx, days)
    fig_learning_curves(ctx)
    fig_central(ctx, summ)
    fig_timeseries(ctx)
    fig_heatmap(ctx)
    fig_network(ctx)
    fig_splits(ctx)
    fig_reaction(ctx)
    fig_ablations(ctx, abl)
    fig_timing(ctx)
    fig_forms(ctx)
    print(f"Figures in {ctx.fig}, tables in {ctx.tab}")


if __name__ == "__main__":
    main()
