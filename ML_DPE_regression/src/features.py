from __future__ import annotations # Permet d'utiliser les annotations de type comme des chaînes de caractères, ce qui est utile pour éviter les problèmes de dépendances circulaires et pour améliorer la lisibilité du code.

from typing import Iterable, Tuple # Importation de types pour les annotations de fonctions. Iterable est utilisé pour indiquer que la fonction accepte n'importe quel type d'itérable (comme les listes, les tuples, etc.), et Tuple est utilisé pour indiquer que la fonction retourne un tuple de types spécifiques.

import pandas as pd # Importation de la bibliothèque pandas, qui est largement utilisée pour la manipulation et l'analyse de données en Python. Elle fournit des structures de données flexibles et des outils pour travailler avec des données tabulaires (DataFrames).

from ML_DPE_regression.src.config import (  # Importation de constantes de configuration définies dans le module config. Ces constantes représentent les chemins vers les différents dossiers utilisés dans le projet, tels que les dossiers pour les données, les artefacts, les modèles, les métriques et les préprocesseurs.
    ARTIFACTS_DIR, # Dossier où seront stockés les artefacts générés par le pipeline, comme les modèles entraînés, les préprocesseurs, etc.
    DATA_DIR, # Dossier où sont stockées les données brutes et éventuellement les données transformées.
    METRICS_DIR, # Dossier où seront stockées les métriques d'évaluation des modèles.
    MODELS_DIR, # Dossier où seront stockés les modèles entraînés.
    PREPROCESSORS_DIR, # Dossier où seront stockés les préprocesseurs utilisés pour transformer les données avant l'entraînement ou la prédiction.
)

# -----------------------------
# Définition des features
# -----------------------------
# Ces constantes définissent les colonnes utilisées pour l'entraînement du modèle de régression. TARGET_COLUMN est la colonne cible que le modèle doit prédire, tandis que TOP_FEATURES est la liste des colonnes utilisées comme features pour entraîner le modèle. NUMERIC_FEATURES et CATEGORICAL_FEATURES sont des listes optionnelles qui peuvent être utilisées pour différencier les types de features lors du prétraitement des données (par exemple, pour appliquer des transformations spécifiques aux features numériques ou catégoriques).
TARGET_COLUMN: str = "conso_5_usages_ep" # La colonne cible que le modèle doit prédire, représentant la consommation énergétique en 5 usages pour les logements.

TOP_FEATURES: list[str] = [ # La liste des features utilisées pour entraîner le modèle. Ces features ont été sélectionnées en fonction de leur importance pour la prédiction de la consommation énergétique.
    "etiquette_dpe", # L'étiquette DPE (Diagnostic de Performance Énergétique) du logement, qui est une classification de la performance énergétique du bâtiment.
    "surface_habitable_logement", # La surface habitable du logement, qui est une mesure de la taille du logement en mètres carrés.
    "type_batiment", # Le type de bâtiment (par exemple, maison individuelle, appartement, etc.), qui peut influencer la consommation énergétique.
    "type_generateur_n1_ecs_n1", # Le type de générateur pour l'eau chaude sanitaire (ECS), qui peut également influencer la consommation énergétique.
    "annee_construction", # L'année de construction du bâtiment, qui peut être un indicateur de l'efficacité énergétique du bâtiment (les bâtiments plus anciens peuvent être moins efficaces).
    "qualite_isolation_enveloppe", # La qualité de l'isolation de l'enveloppe du bâtiment, qui est un facteur clé pour la consommation énergétique (une meilleure isolation peut réduire la consommation).
]
Optionnel) si tu veux les utiliser dans preprocessing
NUMERIC_FEATURES: list[str] = [
    "surface_habitable_logement", # La surface habitable du logement, qui est une mesure de la taille du logement en mètres carrés.
    "annee_construction", # L'année de construction du bâtiment, qui peut être un indicateur de l'efficacité énergétique du bâtiment (les bâtiments plus anciens peuvent être moins efficaces).
]
# (Optionnel) si tu veux les utiliser dans preprocessing
CATEGORICAL_FEATURES: list[str] = [ 
    "etiquette_dpe", # L'étiquette DPE (Diagnostic de Performance Énergétique) du logement, qui est une classification de la performance énergétique du bâtiment.
    "type_batiment", # Le type de bâtiment (par exemple, maison individuelle, appartement, etc.), qui peut influencer la consommation énergétique.       
    "type_generateur_n1_ecs_n1", # Le type de générateur pour l'eau chaude sanitaire (ECS), qui peut également influencer la consommation énergétique.
    "qualite_isolation_enveloppe",# La qualité de l'isolation de l'enveloppe du bâtiment, qui est un facteur clé pour la consommation énergétique (une meilleure isolation peut réduire la consommation).
]


# -----------------------------
# Fonctions utilitaires
# -----------------------------

# Ces fonctions sont utilisées pour valider la présence des colonnes nécessaires dans les DataFrames, pour sélectionner les features et la cible à partir d'un DataFrame complet, et pour créer les dossiers nécessaires pour stocker les données, les modèles, les métriques, etc. Elles permettent de s'assurer que le pipeline de machine learning fonctionne correctement en vérifiant que toutes les étapes ont les données
def missing_columns(columns: Iterable[str]) -> list[str]: # Cette fonction prend en entrée une liste de colonnes (généralement les colonnes d'un DataFrame) et retourne une liste des colonnes qui sont manquantes parmi celles qui sont nécessaires pour le modèle (c'est-à-dire les features et la colonne cible).
    """Retourne la liste des colonnes manquantes parmi TOP_FEATURES + TARGET_COLUMN."""
    required = set(TOP_FEATURES + [TARGET_COLUMN])
    return [col for col in required if col not in columns]

# Ces fonctions de validation sont utilisées pour s'assurer que les DataFrames utilisés pour l'entraînement et la prédiction contiennent toutes les colonnes nécessaires. Elles vérifient la présence des features et de la colonne cible, et lèvent une exception si
def validate_model_columns(df: pd.DataFrame) -> None: # Cette fonction prend en entrée un DataFrame et vérifie que toutes les colonnes nécessaires pour le modèle (c'est-à-dire les features et la colonne cible) sont présentes. Si des colonnes sont manquantes, elle lève une exception avec un message indiquant quelles colonnes sont absentes.
    """Vérifie que toutes les colonnes nécessaires sont présentes."""
    missing = missing_columns(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

# Cette fonction est un alias pour validate_model_columns, ce qui signifie qu'elle fait exactement la même chose. Elle est simplement nommée de manière à indiquer qu'elle est utilisée spécifiquement pour valider les colonnes lors de l'entraînement du modèle, mais elle peut être utilisée de la même manière que validate_model_columns.
def validate_training_columns(df: pd.DataFrame) -> None:
    """Alias pour validate_model_columns.

    Vérifie les colonnes requises pour l'entraînement.
    """
    return validate_model_columns(df)

# Cette fonction est également un alias pour validate_model_columns, ce qui signifie qu'elle fait exactement la même chose. Elle est nommée de manière à indiquer qu'elle est utilisée spécifiquement pour valider les colonnes lors de la prédiction avec le modèle, mais elle peut être utilisée de la même manière que validate_model_columns.
def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Retourne uniquement les features nécessaires au modèle."""
    missing = [f for f in TOP_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    return df[TOP_FEATURES].copy()

# Cette fonction sélectionne la colonne cible à partir d'un DataFrame complet. Elle vérifie d'abord que la colonne cible est présente dans le DataFrame, et si elle est absente, elle lève une exception avec un message indiquant que la colonne cible est manquante. Si la colonne cible est présente, elle retourne une copie de cette colonne sous forme de Series pandas.
def select_target(df: pd.DataFrame) -> pd.Series:
    """Retourne la colonne cible."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset")
    return df[TARGET_COLUMN].copy()

# Cette fonction combine les fonctions select_features et select_target pour séparer les features (X) et la cible (y) à partir d'un DataFrame complet. Elle retourne un tuple contenant le DataFrame des features et la Series de la cible.
def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Sépare X et y à partir d'un DataFrame complet."""
    return select_features(df), select_target(df)


# -----------------------------
# Création des dossiers
# -----------------------------

# Cette fonction crée les dossiers nécessaires pour stocker les données, les artefacts, les modèles, les métriques et les préprocesseurs. Elle utilise la méthode mkdir de pathlib pour créer chaque dossier, en s'assurant que les dossiers parents sont également créés si nécessaire (grâce à l'argument parents=True) et en évitant de lever une exception si le dossier existe déjà (grâce à l'argument exist_ok=True).
def create_required_directories() -> None:
    """Crée les dossiers nécessaires si absents."""
    for directory in (
        DATA_DIR,
        ARTIFACTS_DIR,
        MODELS_DIR,
        METRICS_DIR,
        PREPROCESSORS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

# Appel de la fonction pour créer les dossiers nécessaires au démarrage du script. Cela garantit que tous les dossiers requis sont présents avant que le reste du code ne s'exécute, ce qui peut éviter des erreurs liées à l'absence de ces dossiers lors de la sauvegarde des données, des modèles, etc.  
create_required_directories()
