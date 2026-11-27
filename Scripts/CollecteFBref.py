import pandas as pd
from io import StringIO

print("Construction du Master Dataset en cours...")

def construire_tableau_unique(chemin_html, annee):
    with open(chemin_html, "r", encoding="utf-8") as f:
        html_content = f.read()
        
    tableaux = pd.read_html(StringIO(html_content))
    
    # On prépare une liste pour stocker les tableaux valides (ceux qui concernent les joueurs)
    tableaux_joueurs = []
    
    for df in tableaux:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(0)
            
        # On ne garde que les tableaux qui ont une colonne 'Player'
        if 'Player' in df.columns:
            # On supprime la ligne "Squad Total" ou "Opponent Total" qui fausse les stats
            df = df[~df['Player'].isin(['Squad Total', 'Opponent Total'])]
            tableaux_joueurs.append(df)
            
    # Le premier tableau (Standard Stats) devient notre base
    df_master = tableaux_joueurs[0]
    
    # On fusionne tous les autres tableaux un par un
    for df_supplementaire in tableaux_joueurs[1:]:
        # On ne garde que la colonne Player et les NOUVELLES colonnes (pour éviter les doublons type "Age_x", "Age_y")
        colonnes_a_ajouter = ['Player'] + [col for col in df_supplementaire.columns if col not in df_master.columns]
        
        # On fait la jointure (merge) sur le nom du joueur
        df_master = pd.merge(df_master, df_supplementaire[colonnes_a_ajouter], on='Player', how='left')

    # Sauvegarde du super-tableau final
    nom_fichier = f"Data/espagne_{annee}_complet.csv"
    df_master.to_csv(nom_fichier, index=False)
    
    print(f"✅ {nom_fichier} créé ! ({len(df_master)} joueurs, {len(df_master.columns)} colonnes)")
    return df_master

# On lance la machine
df_2010 = construire_tableau_unique("Data/page_2010.html", 2010)
df_2026 = construire_tableau_unique("Data/page_2026.html", 2026)

print("\nC'est terminé ! Tu n'as plus que DEUX fichiers au total.")