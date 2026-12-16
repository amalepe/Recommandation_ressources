import os
import psycopg2


# Connexion à PostgreSQL

def connexion():

    return psycopg2.connect(
        os.environ["DATABASE_URL"]
    )


# Création des tables

def initialiser_db():

    conn = connexion()
    curseur = conn.cursor()

    curseur.execute("""
        CREATE TABLE IF NOT EXISTS etudiants (
            student_id VARCHAR(30) PRIMARY KEY,
            date_inscription TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
    """)

    curseur.execute("""
        CREATE TABLE IF NOT EXISTS interactions (
            id SERIAL PRIMARY KEY,
            student_id VARCHAR(30) REFERENCES etudiants(student_id),
            resource_id VARCHAR(20) NOT NULL,
            interaction_type VARCHAR(30) NOT NULL,
            rating INTEGER CHECK (rating BETWEEN 1 AND 5),
            timestamp TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    curseur.close()
    conn.close()

    # Enregistrement d'un étudiant

def ajouter_etudiant(student_id):

    conn = connexion()

    try:
        with conn.cursor() as curseur:

            curseur.execute("""
                INSERT INTO etudiants (student_id)
                VALUES (%s)
                ON CONFLICT (student_id) DO NOTHING
            """, (student_id,))

            ajoute = curseur.rowcount > 0

        conn.commit()

        return ajoute

    finally:
        conn.close()

# Enregistrement d'une interaction

def ajouter_interaction(student_id, resource_id,
                        interaction_type, rating=None):

    conn = connexion()

    try:
        with conn.cursor() as curseur:

            curseur.execute("""
                INSERT INTO interactions
                (student_id, resource_id, interaction_type, rating)
                VALUES (%s, %s, %s, %s)
            """, (student_id, resource_id,
                  interaction_type, rating))

        conn.commit()

    finally:
        conn.close()
# Récupération de l'historique d'un étudiant

def recuperer_historique(student_id):

    conn = connexion()

    try:
        with conn.cursor() as curseur:

            curseur.execute("""
                SELECT resource_id
                FROM interactions
                WHERE student_id = %s
                ORDER BY timestamp ASC, id ASC
            """, (student_id,))

            resultats = curseur.fetchall()

            historique = [ligne[0] for ligne in resultats]

            return historique

    finally:
        conn.close()