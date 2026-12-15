from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

from moteur import load_artifacts, recommend
from moteur_reel import recommander_reel, config_reel
import os
from database import initialiser_db

app = FastAPI(title="API de recommandation pédagogique")

artifacts = load_artifacts()

# 1. Requête OULAD

class Requete(BaseModel):

    historique: list[int] = Field(default_factory=list)

    modele: Literal[
        "Popularité",
        "Item-Based",
        "TF-IDF",
        "SASRec",
        "BERT4Rec",
        "SASRec + MMR",
        "BERT4Rec + MMR"
    ] = "SASRec + MMR"

    lam: float = Field(default=0.7, ge=0, le=1)


# 2. Requête du catalogue réel

class RequeteReelle(BaseModel):

    historique: list[str] = Field(default_factory=list)


# 3. Accueil

@app.get("/")
def accueil():

    return {"message": "API de recommandation active"}


# 4. Recommandation OULAD

@app.post("/recommend")
def recommandation(req: Requete):

    resultats = recommend(
        req.modele,
        req.historique,
        artifacts,
        req.lam
    )

    ids = artifacts["ids"]

    ressources = [
        int(ids[int(i) - 1]) for i in resultats
    ]

    return {
        "modele": req.modele,
        "recommandations": ressources
    }


# 5. Recommandation du catalogue réel

@app.post("/recommend/reel")
def recommandation_reelle(req: RequeteReelle):

    resultats = recommander_reel(req.historique)

    return {
        "modele": "Embeddings sémantiques + MMR",
        "gamma": config_reel["gamma"],
        "recommandations":
            resultats["resource_id"].tolist()
    }
@app.on_event("startup")
def demarrage():

    if os.getenv("DATABASE_URL"):
        initialiser_db()
        print("Base de données initialisée.")