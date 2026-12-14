from fastapi import FastAPI
from pydantic import BaseModel
from moteur import load_artifacts, recommend

app = FastAPI(title="API Recommandation OULAD")

artifacts = load_artifacts()


class Requete(BaseModel):
    historique: list[int] = []
    modele: str = "SASRec + MMR"
    lam: float = 0.7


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
