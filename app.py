import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

# 1. Configuration de la page
st.set_page_config(
    page_title="La Roja : Analyse Exploratoire (2010 vs 2026)",
    page_icon="🇪🇸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Design CSS Infaillible : Split-Screen HTML & Glassmorphism
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    /* On force Streamlit à être 100% transparent pour voir nos images derrière */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: transparent !important;
        background-color: transparent !important;
    }

    /* --- VRAIS BLOCS HTML D'ARRIÈRE-PLAN --- */
    .bg-gauche {
        position: fixed;
        top: 0;
        left: 0;
        width: 50vw;
        height: 100vh;
        background: 
            linear-gradient(rgba(15, 20, 30, 0.75), rgba(10, 15, 25, 0.98)),
            url("https://i.pinimg.com/736x/c1/23/40/c1234043e52d6ea466e4bfc718d2d3ea.jpg") center/cover no-repeat;
        z-index: -999;
    }

    .bg-droite {
        position: fixed;
        top: 0;
        right: 0;
        width: 50vw;
        height: 100vh;
        background: 
            linear-gradient(rgba(15, 20, 30, 0.75), rgba(10, 15, 25, 0.98)),
            url("https://i.pinimg.com/736x/41/79/60/4179602393445ab052cf0d4843642b6a.jpg") top center/cover no-repeat;
        z-index: -999;
    }

    /* --- LA SIDEBAR IMMERSIVE --- */
    [data-testid="stSidebar"] {
        background: 
            linear-gradient(180deg, rgba(15, 20, 30, 0.9) 0%, rgba(198, 11, 30, 0.6) 100%),
            url("https://i.pinimg.com/736x/1c/02/e4/1c02e4ce07db1ba881fc391d8d45d5ea.jpg") center/cover no-repeat !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    [data-testid="stSidebar"] * {
        color: #f1f5f9;
        text-shadow: 0px 2px 4px rgba(0,0,0,0.8);
    }

    /* --- TITRES NÉON --- */
    .main-title {
        background: linear-gradient(90deg, #FFC400 0%, #ffdf73 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.2em;
        font-weight: 800;
        margin-bottom: 5px;
        padding-top: 10px;
        text-shadow: 0px 4px 20px rgba(255, 196, 0, 0.3);
        text-align: center;
        letter-spacing: -1px;
    }
    
    .sub-title {
        color: #e2e8f0;
        font-size: 1.15em;
        margin-bottom: 40px;
        font-weight: 300;
        text-align: center;
        text-shadow: 0px 2px 4px rgba(0,0,0,0.8);
    }

    /* --- LE TABLEAU EN VERRE TREMPÉ --- */
    .roja-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        margin: 20px 0;
        background: rgba(20, 25, 35, 0.4);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.15);
        overflow: hidden;
        box-shadow: 0 20px 40px rgba(0,0,0,0.5);
    }
    .roja-table th {
        background: rgba(198, 11, 30, 0.7);
        color: #FFC400;
        padding: 18px 20px;
        text-align: left;
        font-weight: 600;
        font-size: 1.1em;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .roja-table td {
        padding: 16px 20px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        color: #ffffff;
        font-weight: 400;
        font-size: 1.05em;
    }
    .roja-table tbody tr:hover {
        background-color: rgba(255, 255, 255, 0.1);
        transition: 0.3s ease;
    }

    .club-logo {
        width: 28px;
        height: 28px;
        object-fit: contain;
        vertical-align: middle;
        margin-right: 12px;
        filter: drop-shadow(0px 2px 5px rgba(255,255,255,0.2));
    }

    /* --- LA BOÎTE D'ANALYSE --- */
    .analysis-box {
        background: rgba(20, 25, 35, 0.5);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        padding: 30px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-left: 6px solid #FFC400;
        box-shadow: 0 20px 40px rgba(0,0,0,0.5);
        margin-top: 35px;
        color: #f1f5f9;
        line-height: 1.8;
        font-size: 1.05em;
        text-shadow: 0px 1px 2px rgba(0,0,0,0.5);
    }
    .analysis-box h3 {
        color: #FFC400;
        margin-top: 0;
        font-weight: 600;
        margin-bottom: 15px;
        letter-spacing: 0.5px;
        text-shadow: none;
    }
    </style>

    <!-- LES DEUX IMAGES INJECTÉES DIRECTEMENT DANS LA PAGE -->
    <div class="bg-gauche"></div>
    <div class="bg-droite"></div>
""", unsafe_allow_html=True)

# 3. Chargement des données
@st.cache_data
def load_data():
    return pd.read_csv('notebooks/espagne_historique_propre.csv')

df = load_data()

# --- Données de la partie ML (générées par Scripts/ML.py) ---
@st.cache_data
def load_ml():
    try:
        return pd.read_csv('Data/joueurs_scores.csv'), pd.read_csv('Data/sosies.csv')
    except FileNotFoundError:
        return None, None

scores, sosies = load_ml()

ROLES = {"GK": "Gardien", "DEF": "Défenseur", "MID": "Milieu", "ATT": "Attaquant"}
COMPOSANTES = {"dispo": "Disponibilité", "prod": "Production", "impact": "Impact collectif", "disc": "Discipline"}
POIDS_DEFAUT = {  # identiques à ML.py
    "GK":  {"dispo": 0.30, "prod": 0.40, "impact": 0.30, "disc": 0.00},
    "DEF": {"dispo": 0.40, "prod": 0.15, "impact": 0.30, "disc": 0.15},
    "MID": {"dispo": 0.30, "prod": 0.35, "impact": 0.25, "disc": 0.10},
    "ATT": {"dispo": 0.15, "prod": 0.55, "impact": 0.20, "disc": 0.10},
}
FORMATIONS = {"4-3-3": (4, 3, 3), "4-4-2": (4, 4, 2), "3-5-2": (3, 5, 2)}
ROUGE, JAUNE = "#C60B1E", "#FFC400"

def calcul_score(df_s, poids_perso=None):
    """Score composite = somme pondérée des percentiles (poids par rôle, ou poids perso identiques partout)."""
    def f(r):
        w = poids_perso if poids_perso else POIDS_DEFAUT[r["Rôle"]]
        tot = sum(w.values()) or 1
        return sum(w[k] * r[f"S_{k}"] for k in w) / tot
    return df_s.apply(f, axis=1)

def nom_court(n):
    return {"Fabián Ruiz Peña": "Fabián", "Gerard Piqué": "Piqué", "Marc Cucurella": "Cucurella"}.get(n, n.split()[-1])

def dessiner_terrain(xi, formation):
    d, m, a = FORMATIONS[formation]
    lignes = [("GK", 1, 9), ("DEF", d, 28), ("MID", m, 52), ("ATT", a, 78)]
    fig, ax = plt.subplots(figsize=(7, 9))
    fig.patch.set_alpha(0); ax.set_facecolor("#14532d")
    lw, c = 1.6, "white"
    ax.add_patch(Rectangle((-3, -3), 106, 106, fc="#14532d", ec="none", zorder=0))
    ax.add_patch(Rectangle((0, 0), 100, 100, fill=False, ec=c, lw=lw))
    ax.plot([0, 100], [50, 50], c=c, lw=lw)
    ax.add_patch(Circle((50, 50), 9, fill=False, ec=c, lw=lw))
    for y0 in (0, 84):
        ax.add_patch(Rectangle((22, y0), 56, 16, fill=False, ec=c, lw=lw))
    for role, n, y in lignes:
        joueurs = xi[xi["Rôle"] == role].sort_values("Génération")
        xs = [50] if n == 1 else np.linspace(14, 86, n)
        for x, (_, p) in zip(xs, joueurs.iterrows()):
            col = ROUGE if p["Génération"] == 2010 else JAUNE
            ax.scatter(x, y, s=1100, c=col, ec="white", lw=2, zorder=3)
            ax.text(x, y, int(p["Génération"]) % 100, ha="center", va="center", fontsize=11,
                    fontweight="bold", color="white" if col == ROUGE else "black", zorder=4)
            ax.text(x, y - 7.2, nom_court(p["Player"]), ha="center", va="center", fontsize=10.5,
                    fontweight="bold", color="white", zorder=4)
    ax.set_xlim(-3, 103); ax.set_ylim(-3, 103); ax.axis("off")
    return fig

def barres_composantes(p1, p2):
    labels = list(COMPOSANTES.values())
    v1 = [p1[f"S_{k}"] * 100 for k in COMPOSANTES]; v2 = [p2[f"S_{k}"] * 100 for k in COMPOSANTES]
    y = np.arange(len(labels)); h = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.6)); fig.patch.set_alpha(0); ax.set_facecolor("none")
    c1 = ROUGE if p1["Génération"] == 2010 else JAUNE
    c2 = ROUGE if p2["Génération"] == 2010 else JAUNE
    ax.barh(y - h/2, v1, h, color=c1, label=f"{p1['Player']} ({int(p1['Génération'])})")
    ax.barh(y + h/2, v2, h, color=c2, label=f"{p2['Player']} ({int(p2['Génération'])})", alpha=0.85)
    ax.set_yticks(y); ax.set_yticklabels(labels, color="white"); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.tick_params(colors="white")
    ax.set_xlabel("Percentile dans le rôle (100 = meilleur)", color="white")
    for sp in ax.spines.values(): sp.set_visible(False)
    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    for t in leg.get_texts(): t.set_color("white")
    fig.tight_layout()
    return fig

def carte(titre, corps):
    st.markdown(f'<div class="analysis-box" style="margin-top:20px"><h3>{titre}</h3>{corps}</div>', unsafe_allow_html=True)

def titre_page(txt):
    st.markdown(f'<h3 style="color:#FFC400; margin-bottom: 20px; text-shadow: 0 2px 4px rgba(0,0,0,0.5);">{txt}</h3>', unsafe_allow_html=True)

# Fonction sécurisée
def get_stat(df, gen, col, metric):
    df_g = df[df['Génération'] == gen]
    if col not in df.columns or df_g.empty:
        return "N/C"
    if metric == 'mean':
        return f"{round(df_g[col].mean(), 1)}%"
    elif metric == 'sum':
        return int(df_g[col].sum())
    return "N/C"

# 4. En-tête de l'application
st.markdown('<div class="main-title">La Roja Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Comparaison macroscopique et analyse comportementale des générations dorées (2010 vs 2026).</div>', unsafe_allow_html=True)

# Sidebar avec label corrigé
st.sidebar.markdown("### 🎛️ Navigation")
menu = st.sidebar.radio("Navigation", ["📊 Tableau Comparatif & Analyse", "🏆 Onze Hybride 2010 × 2026", "🧬 Sosies par poste", "📋 Explorateur de Données"], label_visibility="collapsed")

if menu == "📊 Tableau Comparatif & Analyse":
    
    barca_logo_url = "https://a.espncdn.com/i/teamlogos/soccer/500/83.png"

    # Tableau HTML (sans tabulations au début pour éviter le bug Streamlit)
    html_table = f"""
<table class="roja-table">
    <thead>
        <tr>
            <th>Indicateur Stratégique</th>
            <th> Génération 2010</th>
            <th> Génération 2026</th>
        </tr>
    </thead>
    <tbody>
        <tr>
           <td><b>Matchs Disputés</b></td>
           <td>7</td>
           <td>8</td>
        </tr>
        <tr>
            <td><b>Volume de l'effectif</b></td>
            <td>{len(df[df['Génération'] == 2010])} joueurs</td>
            <td>{len(df[df['Génération'] == 2026])} joueurs</td>
        </tr>
        <tr>
            <td><b>Moyenne d'âge</b></td>
            <td>26.4</td>
            <td>26.9</td>
        </tr>
        <tr>
            <td><b>Meilleur Buteur</b></td>
            <td><b>David Villa</b></td>
            <td><b>Mickel Oyarzabal</b></td>
        </tr>
        <tr>
            <td><b>Clean Sheets moyen</b></td>
            <td>5</td>
            <td>7</td>
        </tr>
        <tr>
            <td><b>Temps de jeu typique d'un joueur</b></td>
            <td>423 minutes</td>
            <td>401 minutes</td>
        </tr>
        <tr>
            <td><b>Total Cartons Jaunes</b></td>
            <td>{get_stat(df, 2010, 'CrdY', 'sum')}</td>
            <td>{get_stat(df, 2026, 'CrdY', 'sum')}</td>
        </tr>
        <tr>
            <td><b>Club Dominant</b></td>
            <td><img src="{barca_logo_url}" class="club-logo"> </td>
            <td><img src="{barca_logo_url}" class="club-logo"> </td>
        </tr>
    </tbody>
</table>
"""
    st.markdown(html_table, unsafe_allow_html=True)
    
    # Analyse
    st.markdown("""
    <div class="analysis-box">
        <h3>💡 Synthèse Analytique</h3>
        <p>Ce tableau met en relief les dynamiques structurelles et sportives entre l'effectif champion de 2010 et la sélection de 2026. Concernant le volume et la rotation, on observe les différences de taille d'effectifs et la stabilité du onze type en s'appuyant sur les données de temps de jeu moyen. L'approche de la gestion de la fatigue et du turnover a considérablement évolué au fil des décennies.</p>
        <p>Sur le plan de l'efficacité et des profils, l'analyse identifie directement les buteurs de pointe et l'impact des lignes défensives à travers les Clean Sheets enregistrés. La discipline générale de chaque groupe est également mesurée par l'accumulation des cartons jaunes, ce qui donne une indication claire sur l'intensité des duels menés par chaque génération sur le terrain ainsi que l'évolution de l'arbitrage moderne.</p>
        <p>Enfin, l'hégémonie des clubs reste une donnée fondamentale de cette sélection. Le FC Barcelone s'illustre ici comme le socle de l'ossature de la Roja, confirmant son rôle historique dans l'identité de jeu, la maîtrise de la possession et la cohésion globale de l'équipe nationale espagnole.</p>
    </div>
    """, unsafe_allow_html=True)

elif menu in ("🏆 Onze Hybride 2010 × 2026", "🧬 Sosies par poste") and scores is None:
    st.error("Fichiers `Data/joueurs_scores.csv` et `Data/sosies.csv` introuvables. Lance d'abord :  `python Scripts/ML.py`")

elif menu == "🏆 Onze Hybride 2010 × 2026":
    titre_page("🏆 Le onze idéal : et si on mélangeait les deux générations ?")
    st.markdown("<div style='color:#e2e8f0'>Chaque joueur reçoit un <b>score composite</b> (percentiles dans son rôle : "
                "disponibilité, production, impact collectif, discipline). On retient les meilleurs, poste par poste, "
                "dans les deux effectifs. <span style='color:#FF6B6B'><b>● Rouge = 2010</b></span> &nbsp; "
                "<span style='color:#FFC400'><b>● Jaune = 2026</b></span></div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 2])
    formation = c1.selectbox("Système de jeu", list(FORMATIONS))
    perso = c2.toggle("Personnaliser les pondérations (identiques pour tous les postes)")
    poids = None
    if perso:
        cols = st.columns(4)
        poids = {k: cols[i].slider(v, 0, 100, 25, 5) / 100 for i, (k, v) in enumerate(COMPOSANTES.items())}
        if sum(poids.values()) == 0:
            st.warning("Mets au moins un poids > 0."); st.stop()

    sc = scores.copy()
    sc["ScoreCalc"] = calcul_score(sc, poids)
    el = sc[sc["Éligible"]]
    d, m, a = FORMATIONS[formation]
    besoin = {"GK": 1, "DEF": d, "MID": m, "ATT": a}
    xi = pd.concat([el[el["Rôle"] == r].nlargest(n, "ScoreCalc") for r, n in besoin.items()])

    g, dr = st.columns([3, 2])
    with g:
        st.pyplot(dessiner_terrain(xi, formation))
    with dr:
        n10, n26 = int((xi["Génération"] == 2010).sum()), int((xi["Génération"] == 2026).sum())
        k1, k2 = st.columns(2)
        k1.metric("Joueurs de 2010", n10); k2.metric("Joueurs de 2026", n26)
        bilan = (xi.groupby(["Rôle", "Génération"]).size().unstack(fill_value=0)
                   .reindex(["GK", "DEF", "MID", "ATT"]).fillna(0).astype(int))
        bilan.index = [ROLES[r] for r in bilan.index]
        st.markdown("**Répartition par ligne**"); st.dataframe(bilan)
        aff = xi[["Rôle", "Player", "Génération", "Min", "ScoreCalc"]].copy()
        aff["Rôle"] = aff["Rôle"].map(ROLES); aff["Score"] = (aff.pop("ScoreCalc") * 100).round(0).astype(int)
        aff = aff.rename(columns={"Player": "Joueur", "Min": "Minutes"})
        st.dataframe(aff, hide_index=True)

    carte("💡 Lecture & limites",
          f"<p>Avec ces pondérations, le onze compte <b>{n10} joueur(s) de 2010</b> et <b>{n26} de 2026</b>. "
          "Le score ne mesure pas le « talent » pur : il résume ce que les données communes aux deux Coupes du Monde "
          "permettent de comparer (minutes, buts, passes, cartons, +/-).</p>"
          "<p><b>Attention :</b> 7 à 8 matchs seulement par génération. Seuls les joueurs avec au moins 150 minutes sont "
          "éligibles, et les taux par 90 min sont lissés pour éviter les effets de petit échantillon. "
          "Les actions défensives (tacles, interceptions) n'existent que pour 2026 : elles ne sont donc pas utilisées.</p>")

elif menu == "🧬 Sosies par poste":
    titre_page("🧬 Trouver le sosie d'un joueur dans l'autre génération")
    st.markdown("<div style='color:#e2e8f0'>Le sosie est cherché <b>uniquement parmi les joueurs du même rôle</b> "
                "(gardien, défenseur, milieu, attaquant), sur des statistiques communes aux deux éditions. "
                "Le score de ressemblance va de 0 à 100 ; sous 40, il n'y a pas de vrai sosie.</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    gen = c1.radio("Génération du joueur", [2010, 2026], horizontal=True)
    liste = sosies[sosies["Génération"] == gen]["Joueur"].tolist()
    joueur = c2.selectbox("Joueur", liste)
    r = sosies[(sosies["Joueur"] == joueur) & (sosies["Génération"] == gen)].iloc[0]
    p1 = scores[(scores["Player"] == joueur) & (scores["Génération"] == gen)].iloc[0]
    p2 = scores[(scores["Player"] == r["Sosie"]) & (scores["Génération"] == r["Génération_sosie"])].iloc[0]

    sim = r["Ressemblance"]
    verdict = "🟢 Vrai sosie" if sim >= 70 else ("🟡 Profil proche" if sim >= 40 else "🔴 Pas de vrai sosie")
    mutuel = "Oui : il/elle a aussi pour sosie " + joueur if r["Mutuel"] else "Non, la ressemblance n'est pas réciproque"
    carte(f"{joueur} ({gen}) ressemble à {r['Sosie']} ({int(r['Génération_sosie'])})",
          f"<p><b>Ressemblance : {sim:.0f}/100</b> — {verdict}</p>"
          f"<p>Sosie mutuel : {mutuel}.<br>Point commun principal : <b>{r['Point_commun']}</b>. "
          f"Plus gros écart : <b>{r['Plus_gros_écart']}</b>.</p>")
    st.pyplot(barres_composantes(p1, p2))

    st.markdown("**Tous les sosies**")
    t = sosies.copy(); t["Rôle"] = t["Rôle"].map(ROLES)
    st.dataframe(t, hide_index=True)

elif menu == "📋 Explorateur de Données":
    st.markdown('<h3 style="color:#FFC400; margin-bottom: 20px; text-shadow: 0 2px 4px rgba(0,0,0,0.5);">Explorateur détaillé des effectifs</h3>', unsafe_allow_html=True)
    selected_gen = st.selectbox("Filtrer par génération :", ["Toutes les générations", 2010, 2026])
    
    if selected_gen != "Toutes les générations":
        df_filtered = df[df['Génération'] == selected_gen]
    else:
        df_filtered = df
        
    st.dataframe(df_filtered, width='stretch')