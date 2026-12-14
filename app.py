import pandas as pd
import streamlit as st

from moteur import load_artifacts, recommend


@st.cache_resource
def charger_modeles():
    return load_artifacts()


st.set_page_config(page_title="OULAD – Recommandation de ressources", page_icon="📚")
st.title("Recommandation de ressources pédagogiques")
st.write("Démo du moteur séquentiel entraîné sur OULAD.")

try:
    artifacts = charger_modeles()
except Exception as error:
    st.error(str(error))
    st.info("Place le dossier `recommandation_oulad` à côté de `app.py`, puis relance l’application.")
    st.stop()

model_choices = ["SASRec", "SASRec + MMR", "BERT4Rec", "BERT4Rec + MMR", "Popularité", "Item-Based", "TF-IDF"]
default_model = artifacts["config"].get("meilleur_modele", "SASRec")
if default_model not in model_choices:
    default_model = "SASRec"

model_name = st.selectbox("Méthode de recommandation", model_choices, index=model_choices.index(default_model))
if model_name.endswith("MMR"):
    lambda_key = "lambda_bert" if model_name.startswith("BERT4Rec") else "lambda"
    default_lambda = float(artifacts["config"].get(lambda_key, artifacts["config"].get("lambda", 0.7)))
    lam = st.slider("Équilibre pertinence / diversité (λ)", 0.0, 1.0, default_lambda, 0.1)
else:
    lam = float(artifacts["config"].get("lambda", 0.7))

resource_ids = artifacts["ids"]
selected_history = st.multiselect(
    "Ressources déjà consultées (sélectionne-les dans l’ordre)",
    options=resource_ids,
    format_func=lambda item: f"Ressource {item}",
)

if st.button("Générer les recommandations", type="primary"):
    results = recommend(model_name, selected_history, artifacts, lam)
    id_to_idx = {i + 1: resource_id for i, resource_id in enumerate(resource_ids)}
    rows = []
    catalogue = artifacts["catalogue"].set_index("id_site")

    for rank, internal_id in enumerate(results, start=1):
        resource_id = id_to_idx[int(internal_id)]
        row = {"Rang": rank, "ID de la ressource": resource_id}
        if resource_id in catalogue.index:
            metadata = catalogue.loc[resource_id]
            for column in ("activity_type", "week_from", "week_to"):
                if column in catalogue.columns and pd.notna(metadata[column]):
                    row[column] = metadata[column]
        rows.append(row)

    st.subheader("Ressources recommandées")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if not selected_history:
        st.caption("Aucun historique fourni : la popularité sert de solution de repli.")
