"""MLU moyen global sur les scénarios de test (métrique principale de l'énoncé).

Lit uniquement results/tables/summary_cells.csv (pandas seulement, aucun
réentraînement). Moyenne simple des cases (charge x avec/sans pics) du split
'test' ; chaque case compte 30 jours, donc c'est la moyenne sur tous les jours.

Usage (depuis la racine du dépôt) :
    python scripts/table_global.py
"""
from pathlib import Path

import pandas as pd

TAB = Path("results/tables")
cells = pd.read_csv(TAB / "summary_cells.csv")
test = cells[cells["split"] == "test"]

g = (
    test.groupby(["topo", "method"])["mean"]
    .mean()
    .rename("mlu_global")
    .reset_index()
)
ref = g[g["method"] == "ECMP-K"].set_index("topo")["mlu_global"]
orc = g[g["method"] == "LP-oracle"].set_index("topo")["mlu_global"]
stat = g[g["method"] == "LP-static"].set_index("topo")["mlu_global"]
g["vs_ECMP-K_%"] = (1 - g["mlu_global"] / g["topo"].map(ref)) * 100
g["vs_LP-static_%"] = (1 - g["mlu_global"] / g["topo"].map(stat)) * 100
g["ecart_oracle_%"] = (g["mlu_global"] / g["topo"].map(orc) - 1) * 100
g = g.sort_values(["topo", "mlu_global"]).round(3)

g.to_csv(TAB / "table_global.csv", index=False)

lines = [
    "### MLU moyen global sur les scénarios de test (4 charges x avec/sans pics)",
    "",
    "Réduction positive = mieux que la référence. Moyenne des cases ; agents moyennés sur 5 seeds.",
    "",
]
for topo, d in g.groupby("topo"):
    lines += [f"**{topo}**", "", "| Méthode | MLU global | vs ECMP-K | vs LP-static | écart à l'oracle |",
              "|:--|--:|--:|--:|--:|"]
    for _, r in d.iterrows():
        lines.append(
            f"| {r['method']} | {r['mlu_global']:.3f} | {r['vs_ECMP-K_%']:+.1f} % | "
            f"{r['vs_LP-static_%']:+.1f} % | {r['ecart_oracle_%']:+.1f} % |"
        )
    lines.append("")
(TAB / "table_global.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
