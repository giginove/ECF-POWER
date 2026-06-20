#Imports bibliothèques standard
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
#Imports locaux des fonctions
from src.ml_conso.data import load_data
from src.ml_conso.evaluate import evaluate_model
from src.ml_conso.features import select_features, split_data
from src.ml_conso.pipeline import (
    activate_model_version,
    build_pipeline,
    export_model_contract,
    save_model_version,
)
from src.ml_conso.train import log_experiment

#   Ce script est le point d'entrée de l'application. Il orchestre les différentes étapes du projet :
#   - Chargement des données
def log_step(message):
    print("=" * 60)
    print(message)
    print("=" * 60)
# FONCTION DE LOG POUR MIEUX VISUALISER LES ETAPES DANS LA CONSOLE
#   - Sélection des features
#   - Split train/test
#   - Construction du pipeline d'entraînement
#   - Entraînement du modèle
#   - Évaluation du modèle
#   - Log des métriques dans MLflow 
#   - Sauvegarde du modèle et de ses artefacts (features, contrat) dans MLflow et dans un dossier local "artifacts"

def main():
    log_step("CHARGEMENT DES DONNEES")

    df = load_data()
    print(df.shape)

    log_step("SELECTION DES FEATURES")

    df = select_features(df)
    print(df.columns.tolist())

    log_step("SPLIT TRAIN / TEST")

    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train : {X_train.shape}")
    print(f"Test : {X_test.shape}")

    log_step("PIPELINE")

    pipeline = build_pipeline()

    mlflow.set_experiment("electricity_forecasting")

    with mlflow.start_run():
        log_step("ENTRAINEMENT")

        pipeline.fit(X_train, y_train)

        log_step("EVALUATION")

        metrics = evaluate_model(pipeline, X_test, y_test)

        print(metrics)

        log_experiment(metrics)

        log_step("SAUVEGARDE")

        # Remonte de un niveau : de main.py -> ML_CONSO_regression
        artifact_dir = Path(__file__).resolve().parent / "artifacts"
        artifact_dir.mkdir(exist_ok=True)

        save_model_version(pipeline, metrics, "current", artifact_dir)

        activate_model_version("current", artifact_dir)

        mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")

        joblib.dump(X_train.columns.tolist(), artifact_dir / "feature_columns.pkl")

        export_model_contract(X_train.columns.tolist(), artifact_dir)

        print("Model saved.")

    log_step("FIN")


if __name__ == "__main__":
    main()
