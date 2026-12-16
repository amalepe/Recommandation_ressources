from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

from moteur import load_artifacts, recommend
from moteur_reel import recommander_reel, config_reel
import os
from fastapi import FastAPI, HTTPException
from psycopg2.errors import ForeignKeyViolation

from database import (
    initialiser_db,
    ajouter_etudiant,
    ajouter_interaction,
    recuperer_historique
)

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

# Informations de l'étudiant

class Etudiant(BaseModel):

    student_id: str = Field(
        min_length=1,
        max_length=30,
        pattern=r"^[a-zA-Z0-9_-]+$"
    )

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

# 6. Enregistrement d'un étudiant

@app.post("/etudiant")
def enregistrer_etudiant(req: Etudiant):

    ajoute = ajouter_etudiant(req.student_id)

    if ajoute:
        message = "Étudiant enregistré avec succès"
    else:
        message = "Étudiant déjà existant"

    return {
        "message": message,
        "student_id": req.student_id
    }

# Informations d'une interaction

class Interaction(BaseModel):

    student_id: str = Field(
        min_length=1,
        max_length=30
    )

    resource_id: str = Field(
        pattern=r"^R(00[1-9]|0[12][0-9]|030)$"
    )

    interaction_type: Literal[
        "consultation",
        "evaluation"
    ] = "consultation"

    rating: int | None = Field(
        default=None,
        ge=1,
        le=5
    )
# 7. Enregistrement d'une interaction

@app.post("/interaction")
def enregistrer_interaction(req: Interaction):

    if req.interaction_type == "evaluation" and req.rating is None:
        raise HTTPException(
            status_code=422,
            detail="Une évaluation nécessite une note"
        )

    if req.interaction_type == "consultation" and req.rating is not None:
        raise HTTPException(
            status_code=422,
            detail="Une consultation ne nécessite pas de note"
        )

    try:
        ajouter_interaction(
            req.student_id,
            req.resource_id,
            req.interaction_type,
            req.rating
        )

    except ForeignKeyViolation:
        raise HTTPException(
            status_code=404,
            detail="Étudiant inexistant"
        )

    return {
        "message": "Interaction enregistrée avec succès",
        "student_id": req.student_id,
        "resource_id": req.resource_id,
        "interaction_type": req.interaction_type,
        "rating": req.rating
    }

# 8. Historique d'un étudiant

@app.get("/historique/{student_id}")
def historique_etudiant(student_id: str):

    historique = recuperer_historique(student_id)

    return {
        "student_id": student_id,
        "nombre_interactions": len(historique),
        "historique": historique
    }
# 9. Recommandation personnalisée par étudiant

@app.get("/recommend/etudiant/{student_id}")
def recommandation_etudiant(student_id: str):

    # Récupérer l'historique depuis PostgreSQL
    historique = recuperer_historique(student_id)

    # Vérifier la présence d'interactions
    if not historique:
        return {
            "student_id": student_id,
            "message": "Aucune interaction disponible",
            "recommandations": []
        }

    # Appeler notre moteur de recommandation
    resultats = recommander_reel(historique)

    # Retourner les recommandations
    return {
        "student_id": student_id,
        "nombre_interactions": len(historique),
        "historique": historique,
        "gamma": config_reel["gamma"],
        "recommandations":
            resultats["resource_id"].tolist()
    }    