import pandas as pd  #Importation de la bibliothèque pandas pour la manipulation des données

from ML_DPE_regression.src.config import DATA_DIR #Importation de la constante DATA_DIR depuis le module de configuration pour accéder au dossier des données


def load_raw_data(filename: str = "dpe_processed_03032026.csv") -> pd.DataFrame: #Fonction pour charger les données brutes à partir d'un fichier CSV, avec un nom de fichier par défaut de "dpe_processed_03032026.csv"
    file_path = DATA_DIR / filename #Construction du chemin complet vers le fichier de données en combinant le dossier DATA_DIR et le nom de fichier fourni en argument

    if not file_path.exists(): #Vérification de l'existence du fichier de données, et levée d'une exception FileNotFoundError avec un message d'erreur clair si le fichier n'est pas trouvé
        raise FileNotFoundError(f"Data file not found: {file_path}") #Levée d'une exception FileNotFoundError avec un message d'erreur clair si le fichier de données n'est pas trouvé

    return pd.read_csv( #Lecture du fichier CSV en utilisant pandas, avec des paramètres spécifiques pour le séparateur, le caractère de citation, le séparateur décimal, l'encodage et la gestion de la mémoire
        file_path,
        sep=";",
        quotechar='"',
        decimal=",",
        encoding="utf-8",
        low_memory=False,
    )
