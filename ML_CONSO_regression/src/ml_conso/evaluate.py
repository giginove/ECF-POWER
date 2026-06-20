#import des bibliothèques 
#import des métriques d'évaluation
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#évaluation des performances de modèles entrainés 
def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    #calcul des métriques  rmse, mae, r2
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    mae = mean_absolute_error(y_test, predictions)

    r2 = r2_score(y_test, predictions)

    metrics = {"rmse": float(rmse), "mae": float(mae), "r2": float(r2)} #création des dictionnaires des métriques

    return metrics # la fonction renvoie les performances du modèle

# alias qui appelle directement evaluate_model 
def compute_metrics(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)

#calcule l'importance des variables 
def compute_feature_importance(model, X, y, feature_names):
    if not hasattr(model, "feature_importances_"):
        model.fit(X, y)

    return dict(zip(feature_names, model.feature_importances_))
