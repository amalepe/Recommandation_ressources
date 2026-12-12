from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import torch
from torch import nn


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "recommandation_oulad"


class SASRec(nn.Module):
    def __init__(self, n_items, max_length):
        super().__init__()
        self.embedding = nn.Embedding(n_items + 3, 32)
        self.position = nn.Embedding(max_length, 32)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True,
        )
        self.sortie = nn.Linear(32, n_items)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        hidden = self.embedding(x) + self.position(positions)
        causal_mask = torch.triu(
            torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        hidden = self.transformer(hidden, src_mask=causal_mask)
        return self.sortie(hidden[:, -1, :])


class BERT4Rec(nn.Module):
    def __init__(self, n_items, max_length):
        super().__init__()
        self.embedding = nn.Embedding(n_items + 3, 32)
        self.position = nn.Embedding(max_length + 1, 32)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True,
        )
        self.sortie = nn.Linear(32, n_items)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        hidden = self.embedding(x) + self.position(positions)
        hidden = self.transformer(hidden, src_key_padding_mask=(x == 0))
        return self.sortie(hidden)


@st.cache_resource
def load_artifacts():
    required = [
        "config.json",
        "sasrec.pt",
        "bert4rec.pt",
        "scores_et_similarites.npz",
        "catalogue.csv",
    ]
    missing = [name for name in required if not (DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Fichiers manquants dans recommandation_oulad : " + ", ".join(missing)
        )

    with open(DATA_DIR / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_items = int(config["N"])
    max_length = int(config["L"])
    ids_ressources = [int(item) for item in config["ids_ressources"]]
    item_to_idx = {item: i + 1 for i, item in enumerate(ids_ressources)}

    arrays = np.load(DATA_DIR / "scores_et_similarites.npz")
    popularity = arrays["popularite"]
    sim_cf = arrays["sim_cf"]
    sim_content = arrays["sim_contenu"]

    sasrec = SASRec(n_items, max_length).to(device)
    sasrec.load_state_dict(torch.load(DATA_DIR / "sasrec.pt", map_location=device))
    sasrec.eval()

    bert4rec = BERT4Rec(n_items, max_length).to(device)
    bert4rec.load_state_dict(torch.load(DATA_DIR / "bert4rec.pt", map_location=device))
    bert4rec.eval()

    catalogue = pd.read_csv(DATA_DIR / "catalogue.csv")
    catalogue["id_site"] = catalogue["id_site"].astype(int)

    return {
        "config": config,
        "device": device,
        "ids": ids_ressources,
        "item_to_idx": item_to_idx,
        "popularity": popularity,
        "sim_cf": sim_cf,
        "sim_content": sim_content,
        "sasrec": sasrec,
        "bert4rec": bert4rec,
        "catalogue": catalogue,
    }


def top_k(scores, k):
    return (np.argsort(-np.asarray(scores), kind="stable")[:k] + 1).tolist()


def normalize(scores):
    scores = np.asarray(scores, dtype=float)
    spread = scores.max() - scores.min()
    if spread == 0:
        return np.zeros_like(scores)
    return (scores - scores.min()) / spread


def encode_history(resource_ids, item_to_idx, config):
    max_length = int(config["L"])
    encoded = [item_to_idx.get(resource_id, int(config["UNK"])) for resource_id in resource_ids]
    encoded = encoded[-max_length:]
    return [int(config["PAD"])] * (max_length - len(encoded)) + encoded


def content_scores(sequence, sim_content, popularity, n_items):
    known = [item - 1 for item in sequence if 1 <= item <= n_items]
    if not known:
        return popularity.copy()
    return sim_content[known].mean(axis=0)


def sequential_scores(model_name, sequence, artifacts):
    config = artifacts["config"]
    device = artifacts["device"]
    model = artifacts["sasrec"] if model_name == "SASRec" else artifacts["bert4rec"]
    x = torch.tensor([sequence], dtype=torch.long, device=device)

    with torch.no_grad():
        if model_name == "BERT4Rec":
            mask = torch.full((1, 1), int(config["MASK"]), dtype=torch.long, device=device)
            logits = model(torch.cat([x, mask], dim=1))[:, -1, :]
        else:
            logits = model(x)

    scores = logits[0].detach().cpu().numpy()
    if not any(1 <= item <= int(config["N"]) for item in sequence):
        return artifacts["popularity"].copy()
    return scores


def recommend(model_name, history_ids, artifacts, lam):
    config = artifacts["config"]
    n_items = int(config["N"])
    sequence = encode_history(history_ids, artifacts["item_to_idx"], config)
    popularity = artifacts["popularity"]

    if model_name == "Popularité":
        return top_k(popularity, int(config["K"]))

    if model_name == "Item-Based":
        known = [item - 1 for item in sequence if 1 <= item <= n_items]
        scores = popularity.copy() if not known else artifacts["sim_cf"][known].mean(axis=0)
        return top_k(scores, int(config["K"]))

    if model_name == "TF-IDF":
        return top_k(
            content_scores(sequence, artifacts["sim_content"], popularity, n_items),
            int(config["K"]),
        )

    if model_name in ("SASRec", "SASRec + MMR"):
        sequence_scores = sequential_scores("SASRec", sequence, artifacts)
    else:
        sequence_scores = sequential_scores("BERT4Rec", sequence, artifacts)

    if model_name in ("SASRec", "BERT4Rec"):
        return top_k(sequence_scores, int(config["K"]))

    if not any(1 <= item <= n_items for item in sequence):
        return top_k(popularity, int(config["K"]))

    content = content_scores(sequence, artifacts["sim_content"], popularity, n_items)
    candidates = sorted(set(top_k(content, 30)) | set(top_k(sequence_scores, 10)))
    relevance = 0.8 * normalize(sequence_scores) + 0.2 * normalize(content)

    selected = []
    available = candidates.copy()
    while available and len(selected) < int(config["K"]):
        best_item = max(
            available,
            key=lambda item: lam * relevance[item - 1]
            - (1 - lam) * max(
                (artifacts["sim_content"][item - 1, previous - 1] for previous in selected),
                default=0,
            ),
        )
        selected.append(best_item)
        available.remove(best_item)
    return selected


st.set_page_config(page_title="OULAD – Recommandation de ressources", page_icon="📚")
st.title("Recommandation de ressources pédagogiques")
st.write("Démo du moteur séquentiel entraîné sur OULAD.")

try:
    artifacts = load_artifacts()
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
