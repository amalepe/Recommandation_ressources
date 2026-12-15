import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


# 1. Chemin du dossier Data

DATA_DIR = Path(__file__).resolve().parent / "Data"


# 2. Charger le catalogue réel

catalogue = pd.read_csv(
    DATA_DIR / "catalogue_reel.csv"
)


# 3. Charger les embeddings

donnees = np.load(DATA_DIR / "embeddings_reels.npz")

embeddings_reels = donnees["embeddings"]
ids_reels = donnees["resource_ids"].tolist()


# 4. Charger la configuration

with open(DATA_DIR / "config_reel.json", encoding="utf-8") as f:
    config_reel = json.load(f)


# 5. Calculer la similarité sémantique

ids = catalogue["resource_id"].tolist()

indices = [ids_reels.index(r) for r in ids]

matrice_similarite = cosine_similarity(
    embeddings_reels[indices]
)


# 6. Fonction de recommandation avec MMR

def recommander_reel(historique):

    k = config_reel["K"]
    gamma = config_reel["gamma"]

    indices = [
        ids.index(r) for r in historique
        if r in ids
    ]

    # Étudiant sans historique
    # Étudiant sans historique
    if not indices:
        resultat = catalogue[
        catalogue["level"] == "Débutant"
        ].head(k).copy()
        resultat["score"] = 0.0
        return resultat

    # Scores de pertinence
    scores = matrice_similarite[indices].mean(axis=0)

    # Ressources non consultées
    candidats = [
        i for i in range(len(catalogue))
        if i not in indices
    ]

    # Diversification MMR
    selection = []

    while candidats and len(selection) < k:

        meilleur = max(
            candidats,
            key=lambda i: gamma * scores[i]
            - (1 - gamma) * max(
                [matrice_similarite[i, j] for j in selection],
                default=0
            )
        )

        selection.append(meilleur)
        candidats.remove(meilleur)

    # Résultat final
    resultat = catalogue.iloc[selection].copy()
    resultat["score"] = scores[selection]

    return resultat


# 7. Test du moteur

if __name__ == "__main__":
    print("Nombre de ressources :", len(catalogue))
    print("Embeddings :", embeddings_reels.shape)
    print("Matrice :", matrice_similarite.shape)
    print("Gamma :", config_reel["gamma"])
    print("Modèle principal :", config_reel["modele_principal"])

    historique = []

    resultat = recommander_reel(historique)

    print("\nRecommandations :")
    print(resultat[["resource_id", "title", "score"]])