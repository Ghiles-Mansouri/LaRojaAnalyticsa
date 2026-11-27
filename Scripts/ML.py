"""
ML.py — Suite du projet « La Roja : 2010 vs 2026 »
===================================================
Constat de l'été dernier : un clustering non supervisé sur 49 joueurs mélangeait
gardiens, défenseurs et attaquants, avec 5 variables bruitées → pas de sens.

Nouvelle approche (transparente, interprétable, exploitable) :

  1. RÔLES      : chaque joueur est rangé dans un rôle (GK / DEF / MID / ATT).
                  On ne compare QUE des joueurs de même rôle.
  2. FIABILITÉ  : seuls les joueurs avec assez de minutes sont « éligibles »
                  (sur 7-8 matchs, un joueur à 20 min ne veut rien dire).
                  Les taux par 90 min sont « rétrécis » vers la moyenne du rôle
                  (shrinkage) pour qu'un but en 30 min ne donne pas 3 buts/90.
  3. SCORE      : 4 composantes, converties en percentiles dans le rôle :
                    - Disponibilité (Min%)      : le choix du sélectionneur
                    - Production    (G+A / 90)  : (GK : clean sheets %)
                    - Impact        (+/-90 relatif à l'équipe) (GK : buts encaissés/90)
                    - Discipline    (cartons jaunes / 90, inversé)
  4. SOSIES     : plus proche voisin DANS LE MÊME RÔLE, entre les deux générations,
                  avec un score de ressemblance 0-100 et les points communs / écarts.
  5. ONZE HYBRIDE : meilleur XI possible en piochant dans les deux générations
                  (le score composite est recalculé dans l'app avec tes pondérations).

Sorties (dans Data/) :
  - joueurs_scores.csv
  - sosies.csv

Lancer depuis n'importe où :   python Scripts/ML.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paramètres
# --------------------------------------------------------------------------
MIN_ELIGIBLE = 150      # minutes minimum pour être comparé (≈ 1,7 match complet)
SHRINK_MIN = 180        # « poids » du prior : équivaut à 180 min de jeu moyen

# Rôle de base = 1er poste FBref ; corrections manuelles pour les ailiers/milieux
ROLE_FROM_POS = {"GK": "GK", "DF": "DEF", "MF": "MID", "FW": "ATT"}
ROLE_OVERRIDES = {
    "Lamine Yamal": "ATT",     # ailier
    "Nico Williams": "ATT",    # ailier
    "Jesús Navas": "ATT",      # entré comme ailier en 2010
    "Cesc Fàbregas": "MID",    # milieu
}

# Pondérations par défaut du score composite (modifiables dans l'app)
DEFAULT_WEIGHTS = {
    "GK":  {"dispo": 0.30, "prod": 0.40, "impact": 0.30, "disc": 0.00},
    "DEF": {"dispo": 0.40, "prod": 0.15, "impact": 0.30, "disc": 0.15},
    "MID": {"dispo": 0.30, "prod": 0.35, "impact": 0.25, "disc": 0.10},
    "ATT": {"dispo": 0.15, "prod": 0.55, "impact": 0.20, "disc": 0.10},
}

LABELS = {
    "dispo": "Disponibilité (Min%)",
    "prod": "Production (G+A/90)",
    "impact": "Impact collectif (+/-90 relatif)",
    "disc": "Discipline",
}


def find_root() -> Path:
    """Trouve le dossier du projet (celui qui contient Data/)."""
    for start in (Path(__file__).resolve().parent, Path.cwd()):
        for p in [start, *start.parents]:
            if (p / "Data").is_dir():
                return p
    raise FileNotFoundError("Dossier 'Data' introuvable : lance le script depuis AnalyseEspagne/")


# --------------------------------------------------------------------------
# 1. Chargement + harmonisation des deux générations
# --------------------------------------------------------------------------
def load_generation(path: Path, gen: int) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d["Min"].fillna(0) > 0].copy()          # joueurs qui ont joué
    for c in ["Gls", "Ast", "CrdY", "CS%", "onGA", "+/-90", "90s", "Min%"]:
        if c not in d.columns:
            d[c] = 0.0
    d["Ast"] = d["Ast"].fillna(0)
    d["Génération"] = gen
    if "Club" not in d.columns:
        d["Club"] = np.nan
    else:   # "1.es Barcelona" -> "Barcelona"
        d["Club"] = d["Club"].astype(str).str.replace(r"^\d+\.\w+\s+", "", regex=True)
    pos1 = d["Pos"].str.split(",").str[0]
    d["Rôle"] = pos1.map(ROLE_FROM_POS)
    d["Rôle"] = [ROLE_OVERRIDES.get(p, r) for p, r in zip(d["Player"], d["Rôle"])]
    keep = ["Player", "Génération", "Rôle", "Pos", "Club", "Age", "MP", "Starts", "Min", "Min%",
            "Gls", "Ast", "CrdY", "+/-90", "CS%", "onGA", "90s"]
    return d[keep].reset_index(drop=True)


def shrunk_rate(num, minutes, prior_rate, m0=SHRINK_MIN):
    """Taux par 90 min rétréci vers prior_rate (estimation bayésienne simple)."""
    n90 = minutes / 90
    return (num + prior_rate * m0 / 90) / (n90 + m0 / 90)


# --------------------------------------------------------------------------
# 2. Construction des métriques
# --------------------------------------------------------------------------
def build_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Éligible"] = df["Min"] >= MIN_ELIGIBLE

    # Référence « équipe » de chaque génération = +/-90 du joueur le plus utilisé
    team_pm = {g: sub.sort_values("Min", ascending=False).iloc[0]["+/-90"]
               for g, sub in df.groupby("Génération")}
    df["Team_pm90"] = df["Génération"].map(team_pm)

    out = []
    for role, sub in df.groupby("Rôle"):
        sub = sub.copy()
        elig = sub[sub["Éligible"]]
        # priors = moyennes du rôle, pondérées par les minutes
        w = elig["Min"]
        p_gls = elig["Gls"].sum() / (w.sum() / 90)
        p_ast = elig["Ast"].sum() / (w.sum() / 90)
        p_crd = elig["CrdY"].sum() / (w.sum() / 90)

        sub["Gls_90"] = shrunk_rate(sub["Gls"], sub["Min"], p_gls)
        sub["Ast_90"] = shrunk_rate(sub["Ast"], sub["Min"], p_ast)
        sub["Crd_90"] = shrunk_rate(sub["CrdY"], sub["Min"], p_crd)
        sub["GA_90"] = sub["Gls_90"] + sub["Ast_90"]
        # Impact : écart au +/-90 de l'équipe, rétréci vers 0 quand peu de minutes
        sub["Impact"] = sub["Min"] / (sub["Min"] + SHRINK_MIN) * (sub["+/-90"] - sub["Team_pm90"])

        if role == "GK":   # métriques spécifiques gardien
            sub["Prod_val"] = sub["CS%"].fillna(0)
            sub["Impact_val"] = -(sub["onGA"].fillna(0) / sub["90s"].replace(0, np.nan))
        else:
            sub["Prod_val"] = sub["GA_90"]
            sub["Impact_val"] = sub["Impact"]
        sub["Dispo_val"] = sub["Min%"].fillna(0)
        sub["Disc_val"] = -sub["Crd_90"]

        # Percentiles dans le rôle, sur le pool éligible (les 2 générations mélangées)
        for k, col in [("dispo", "Dispo_val"), ("prod", "Prod_val"),
                       ("impact", "Impact_val"), ("disc", "Disc_val")]:
            ref = sub.loc[sub["Éligible"], col]
            sub[f"S_{k}"] = sub[col].apply(lambda v: (ref < v).mean() + 0.5 * (ref == v).mean())
        out.append(sub)
    res = pd.concat(out).sort_values(["Rôle", "Génération", "Min"], ascending=[True, True, False])

    # Score composite par défaut (pondérations par rôle)
    def composite(r):
        w = DEFAULT_WEIGHTS[r["Rôle"]]
        return sum(w[k] * r[f"S_{k}"] for k in w) / sum(w.values())
    res["Score"] = res.apply(composite, axis=1).round(4)
    return res.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Sosies : plus proche voisin dans le même rôle, entre générations
# --------------------------------------------------------------------------
FEATS = {"Dispo_val": "temps de jeu", "Gls_90": "buts/90", "Ast_90": "passes D/90",
         "Crd_90": "cartons/90", "Impact_val": "impact collectif"}
FEATS_GK = {"Dispo_val": "temps de jeu", "Prod_val": "clean sheets", "Impact_val": "buts encaissés"}


def build_sosies(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for role, sub in m[m["Éligible"]].groupby("Rôle"):
        feats = FEATS_GK if role == "GK" else FEATS
        cols = list(feats)
        X = sub[cols].astype(float)
        sd = X.std(ddof=0).replace(0, 1)
        Z = (X - X.mean()) / sd                       # z-scores dans le rôle
        sub = sub.reset_index(drop=True); Z = Z.reset_index(drop=True)

        best = {}
        for i, r in sub.iterrows():
            others = sub.index[sub["Génération"] != r["Génération"]]
            if len(others) == 0:
                continue
            diff = Z.loc[others].values - Z.loc[i].values
            rms = np.sqrt((diff ** 2).mean(axis=1))    # écart moyen en « écarts-types »
            j = others[int(rms.argmin())]
            gaps = np.abs(Z.loc[j].values - Z.loc[i].values)
            best[i] = (j, float(rms.min()), cols[int(gaps.argmin())], cols[int(gaps.argmax())])

        for i, (j, rms, c_near, c_far) in best.items():
            rows.append({
                "Joueur": sub.loc[i, "Player"], "Génération": int(sub.loc[i, "Génération"]),
                "Rôle": role, "Sosie": sub.loc[j, "Player"],
                "Génération_sosie": int(sub.loc[j, "Génération"]),
                "Ressemblance": round(100 * np.exp(-rms), 1),
                "Mutuel": best.get(j, (None,))[0] == i,
                "Point_commun": feats[c_near], "Plus_gros_écart": feats[c_far],
            })
    return pd.DataFrame(rows).sort_values(["Génération", "Rôle", "Ressemblance"],
                                          ascending=[True, True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------
# 4. Onze hybride (version script, pondérations par défaut)
# --------------------------------------------------------------------------
FORMATIONS = {"4-3-3": (4, 3, 3), "4-4-2": (4, 4, 2), "3-5-2": (3, 5, 2)}


def best_xi(m: pd.DataFrame, formation="4-3-3") -> pd.DataFrame:
    d, mi, a = FORMATIONS[formation]
    need = {"GK": 1, "DEF": d, "MID": mi, "ATT": a}
    el = m[m["Éligible"]]
    return pd.concat([el[el["Rôle"] == r].nlargest(n, "Score") for r, n in need.items()])


# --------------------------------------------------------------------------
if __name__ == "__main__":
    root = find_root()
    data = root / "Data"
    df = pd.concat([load_generation(data / "espagne_2010_complet.csv", 2010),
                    load_generation(data / "espagne_2026_complet.csv", 2026)], ignore_index=True)
    m = build_metrics(df)
    s = build_sosies(m)
    m.to_csv(data / "joueurs_scores.csv", index=False, encoding="utf-8-sig")
    s.to_csv(data / "sosies.csv", index=False, encoding="utf-8-sig")

    print(f"✅ {len(m)} joueurs analysés, {int(m['Éligible'].sum())} éligibles (≥ {MIN_ELIGIBLE} min)")
    print("\n🏆 Onze hybride 4-3-3 :")
    xi = best_xi(m)
    print(xi[["Rôle", "Player", "Génération", "Score"]].to_string(index=False))
    print(f"\n   → {(xi['Génération'] == 2010).sum()} joueurs de 2010 / {(xi['Génération'] == 2026).sum()} de 2026")
    print("\n🧬 Sosies :")
    print(s.to_string(index=False))
    print(f"\n💾 Fichiers écrits dans {data}")
