from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
from moteur import load_artifacts, recommend

app = FastAPI(title="API Recommandation OULAD")

artifacts = load_artifacts()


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


@app.get("/")
def accueil():
    return {"message": "API de recommandation active"}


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
