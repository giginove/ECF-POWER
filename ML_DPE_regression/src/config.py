#Importations standard des modules nécessaires
from __future__ import annotations #Pour les annotations de type avancées (Python 3.7+)

from pathlib import Path #Pour la gestion des chemins de fichiers

# Racine du projet (dossier contenant src/, data/, artifacts/, etc.)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

# Dossiers principaux
DATA_DIR: Path = PROJECT_ROOT / "data" #dossier pour les données brutes et traitées
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts" #dossier pour les modèles, métriques, préprocesseurs, prédictions, etc.
MODELS_DIR: Path = ARTIFACTS_DIR / "models" #dossier spécifique pour les modèles entraînés
METRICS_DIR: Path = ARTIFACTS_DIR / "metrics" #dossier spécifique pour les métriques d’évaluation
PREPROCESSORS_DIR: Path = ARTIFACTS_DIR / "preprocessors" #dossier spécifique pour les préprocesseurs
PREDICTIONS_DIR: Path = ARTIFACTS_DIR / "predictions" #dossier spécifique pour les prédictions

# MLflow (utilisation locale par défaut)
MLFLOW_TRACKING_URI: str = (PROJECT_ROOT / "mlruns").resolve().as_uri() #URI pour le suivi local avec MLflow    
MLFLOW_EXPERIMENT_NAME: str = "prediction-energie-logement" #Nom de l'expérience MLflow pour organiser les runs d'entraînement

# Paramètres généraux d’entraînement
TEST_SIZE: float = 0.2 #Proportion des données réservée pour le test
RANDOM_STATE: int = 42 #Graine pour la reproductibilité des résultats (choisie arbitrairement)

# Noms par défaut
DEFAULT_MODEL_NAME: str = "DPE_model" #Nom par défaut pour les modèles entraînés (sans extension)
DEFAULT_PREPROCESSOR_NAME: str = "preprocessor" #Nom par défaut pour les préprocesseurs sérialisés (sans extension)
PRODUCTION_MODEL_FILENAME: str = "DPE_model_latest.pkl"#Nom du fichier de production (bundle contenant modèle et préprocesseur) pour le déploiement 

# Fonctions utilitaires pour la gestion des chemins et des dossiers, garanti que tous les dossier existent avant de les utiliser et sinon ils les créent
def create_required_directories() -> None: 
    """Crée tous les dossiers nécessaires au projet si ils n'existent pas."""
    for directory in (
        DATA_DIR, #dossier pour les données brutes et traitées
        ARTIFACTS_DIR, #dossier pour les modèles, métriques, préprocesseurs, prédictions, etc.
        MODELS_DIR, #dossier spécifique pour les modèles entraînés
        METRICS_DIR, #dossier spécifique pour les métriques d’évaluation 
        PREPROCESSORS_DIR, #dossier spécifique pour les préprocesseurs sérialisés
        PREDICTIONS_DIR, #dossier spécifique pour les prédictions générées par le modèle
    ):
        directory.mkdir(parents=True, exist_ok=True)


def get_model_path( #Fonction pour obtenir le chemin complet d'un modèle donné, avec un suffixe par défaut de ".joblib"
    model_name: str = DEFAULT_MODEL_NAME, suffix: str = ".joblib"
) -> Path:
    """Retourne le chemin du modèle sérialisé pour un nom de modèle donné."""
    return MODELS_DIR / f"{model_name}{suffix}"

#Fonction pour obtenir le chemin complet d'un fichier de métriques pour un modèle donné, avec un suffixe par défaut de "_metrics.json"  
def get_metrics_path(model_name: str) -> Path: #chemin complet du fichier de métriques pour un modèle donné, avec un suffixe par défaut de "_metrics.json"
    """Retourne le chemin du fichier de métriques pour un nom de modèle donné."""
    return METRICS_DIR / f"{model_name}_metrics.json"

#Fonction pour obtenir le chemin complet d'un préprocesseur sérialisé pour un nom de préprocesseur donné, avec un suffixe par défaut de ".joblib"
def get_preprocessor_path(preprocessor_name: str = DEFAULT_PREPROCESSOR_NAME) -> Path:
    """Retourne le chemin du préprocesseur sérialisé.""" 
    return PREPROCESSORS_DIR / f"{preprocessor_name}.joblib"

#Fonction pour obtenir le chemin complet d'un fichier de prédictions pour un modèle donné, avec un suffixe par défaut de "_predictions.csv"
def get_predictions_path(model_name: str) -> Path: #chemin complet du fichier de prédictions pour un modèle donné, avec un suffixe par défaut de "_predictions.csv"
    """Retourne le chemin du fichier de prédictions pour un nom de modèle donné."""
    return PREDICTIONS_DIR / f"{model_name}_predictions.csv"

#Fonction pour obtenir le chemin complet du fichier JSON décrivant le dernier meilleur modèle, utilisé pour le suivi du meilleur modèle et son déploiement
def get_latest_model_info_path() -> Path: #retourne le chemin du fichier JSON décrivant le dernier meilleur modèle, utilisé pour le suivi du meilleur modèle et son déploiement
    """Retourne le chemin du fichier JSON décrivant le dernier meilleur modèle."""
    return MODELS_DIR / "model.latest.json"

#Fonction pour obtenir le chemin complet du bundle de production (modèle sérialisé et préprocesseur) utilisé pour le déploiement, avec un nom de fichier par défaut de "DPE_model_latest.pkl"
def get_production_model_path() -> Path: #retourne le chemin du bundle de production (modèle sérialisé et préprocesseur) utilisé pour le déploiement, avec un nom de fichier par défaut de "DPE_model_latest.pkl"
    """Retourne le chemin du bundle de production (modele.pkl)."""
    return MODELS_DIR / PRODUCTION_MODEL_FILENAME


# Création des dossiers au chargement du module
create_required_directories() #creation de tous les dossiers nécessaires au projet si ils n'existent pas déjà, pour garantir que l'environnement de travail est prêt à être utilisé dès le départ
