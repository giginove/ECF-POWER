from __future__ import annotations

from ML_DPE_regression.src.preprocessing import ProductionPreprocessor

class MLPipeline:
    """
    Pipeline simple qui encapsule uniquement le préprocesseur.
    Il sert à garder une API cohérente et propre pour train.py et predict.py.
    """

    def __init__(self):
        self.preprocessor = ProductionPreprocessor()
        self.feature_names = None

    # ---------------------------------------------------------
    # Méthodes scikit-learn like
    # ---------------------------------------------------------
# Les méthodes fit, transform et fit_transform sont des méthodes standard dans les pipelines de prétraitement de données. La méthode fit entraîne le préprocesseur sur les données d'entrée X, en apprenant les paramètres nécessaires pour le prétraitement (comme les valeurs de remplissage pour les valeurs manquantes ou les mappings pour l'encodage). La méthode transform applique le préprocesseur déjà entraîné à de nouvelles données X, en effectuant les transformations nécessaires. La méthode fit_transform combine les étapes de fit et transform en une seule étape, ce qui est pratique pour entraîner et transformer les données d'entraînement en une seule ligne de code.
    def fit(self, X, y=None):
        """
        Entraîne le préprocesseur sur X.
        """
        self.preprocessor.fit(X)
        self.feature_names = self.preprocessor.feature_names
        return self
 
    def transform(self, X):
        """
        Transforme X avec le préprocesseur déjà entraîné.
        """
        return self.preprocessor.transform(X)

    def fit_transform(self, X, y=None):
        """
        Fit + transform en une seule étape.
        """
        self.fit(X, y)
        return self.transform(X)

    # ---------------------------------------------------------
    # Utilitaires
    # ---------------------------------------------------------
# La méthode get_feature_names retourne les noms des features après le prétraitement. Elle accède à l'attribut feature_names du préprocesseur, qui contient les noms des features sélectionnées pour le modèle après le nettoyage, l'imputation et l'encodage. Si feature_names n'est pas défini, elle retourne une liste vide.
    def get_feature_names(self):
        """
        Retourne les noms des features après preprocessing.
        """
        return self.feature_names or []
