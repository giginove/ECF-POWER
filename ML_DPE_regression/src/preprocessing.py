from __future__ import annotations # Permet d'utiliser des annotations de type qui font référence à des classes définies plus tard dans le code, ce qui est utile pour les méthodes d'instance qui retournent une instance de la classe elle-même (comme les méthodes fit, transform, etc. dans la classe ProductionPreprocessor).

import unicodedata # Ce module fournit des fonctions pour normaliser les chaînes de caractères Unicode, ce qui est utile pour nettoyer et standardiser les données textuelles avant de les encoder en valeurs numériques. Par exemple, la fonction normalize_text utilise unicodedata.normalize pour convertir les caractères accentués en leurs équivalents non accentués, et pour convertir les chaînes en minuscules, ce qui facilite le mapping des valeurs catégorielles à des entiers.

import pandas as pd # La bibliothèque pandas est utilisée pour manipuler les données sous forme de DataFrames, ce qui facilite le nettoyage, la transformation et l'analyse des données. Dans ce code, pandas est utilisé pour gérer les DataFrames d'entrée et de sortie dans les méthodes de prétraitement, pour effectuer des opérations de rempl
from sklearn.model_selection import train_test_split # Cette fonction est utilisée pour diviser les données en ensembles d'entraînement et de test. Elle prend en entrée les features (X) et la cible (y), ainsi que des paramètres tels que la taille de l'ensemble de test et le random state pour assurer la reproductibilité. Elle retourne les ensembles X_train, X_test, y_train, y_test qui sont utilisés pour entraîner le modèle et évaluer ses performances.
from sklearn.preprocessing import StandardScaler# Cette classe est utilisée pour standardiser les features numériques en les centrant sur la moyenne et en les mettant à l'échelle en fonction de l'écart type. Cela peut améliorer les performances de nombreux algorithmes de machine learning qui sont sensibles à l'échelle des données. Dans ce code, un objet StandardScaler est créé dans la classe ProductionPreprocessor et utilisé pour ajuster et transformer les données d'entraînement et de test.

# Importation des constantes et des listes de features définies dans le module config et features. Ces constantes incluent des paramètres tels que RANDOM_STATE et TEST_SIZE, ainsi que les listes de features catégorielles, numériques et les features sélectionnées pour le modèle (TOP_FEATURES). Ces importations permettent d'utiliser ces constantes et listes dans le code de prétraitement pour assurer la cohérence et la facilité de maintenance.
from ML_DPE_regression.src.config import RANDOM_STATE, TEST_SIZE
from ML_DPE_regression.src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TOP_FEATURES,
)
from ML_DPE_regression.src.preprocessing_mappings import MAPPING_TYPE_GENERATEUR

# ============================================================
# 1. MAPPINGS CATEGORIELS
# ============================================================
# Ces dictionnaires sont utilisés pour mapper les valeurs catégorielles des features "etiquette_dpe", "type_batiment" et "qualite_isolation_enveloppe" à des valeurs numériques. Par exemple, "etiquette_dpe" est mappé de "a" à 1, "b" à 2, etc., ce qui permet de convertir ces valeurs en format numérique pour les utiliser dans les modèles de machine learning. De même, "type_batiment" est mappé de "appartement" à 0 et "maison" à 1, et "qualite_isolation_enveloppe" est mappé de "insuffisante" à 1, "moyenne" à 2, etc. Ces mappings sont utilisés dans la méthode _transform_encode de la classe ProductionPreprocessor pour encoder les features catégorielles en valeurs numériques.
ETIQUETTE_MAP = {
    "a": 1,
    "b": 2,
    "c": 3,
    "d": 4,
    "e": 5,
    "f": 6,
    "g": 7,
}
TYPE_BATIMENT_MAP = {"appartement": 0, "maison": 1} # Le mapping pour "type_batiment" est défini de manière à ce que "appartement" soit mappé à 0 et "maison" à 1. Cela permet de convertir cette feature catégorielle en une valeur numérique binaire, ce qui est souvent plus facile à utiliser pour les modèles de machine learning. Si une valeur autre que "appartement" ou "maison" est rencontrée, elle sera mappée à 2 (comme spécifié dans la fonction map_categorical), ce qui peut être traité comme une catégorie "unknown" ou "autre".
QUALITE_ISO_MAP = {"insuffisante": 1, "moyenne": 2, "bonne": 3, "très bonne": 4} # Le mapping pour "qualite_isolation_enveloppe" est défini de manière à ce que "insuffisante" soit mappé à 1, "moyenne" à 2, "bonne" à 3, et "très bonne" à 4. Cela permet de convertir cette feature catégorielle en une échelle numérique ordinale, où des valeurs plus élevées indiquent une meilleure qualité d'isolation de l'enveloppe du bâtiment. Si une valeur autre que celles spécifiées est rencontrée, elle sera mappée à 0 (comme spécifié dans la fonction map_categorical), ce qui peut être traité comme une catégorie "unknown" ou "autre".

MAPPING_PERIODE_TO_ANNEE = { # Ce mapping est utilisé pour imputer les valeurs manquantes de "annee_construction" à partir de la feature "periode_construction". Il associe des plages de périodes de construction à une année représentative. Par exemple, "avant 1948" est mappé à 1923, "1948-1974" est mappé à 1961, etc. Si une valeur de "periode_construction" ne correspond à aucune des clés du mapping, elle sera laissée telle quelle (grâce à fillna) et ne sera pas modifiée.
    "avant 1948": 1923,
    "1948-1974": 1961,
    "1975-1977": 1975,
    "1978-1982": 1980,
    "1983-1988": 1985,
    "1989-2000": 1995,
    "2001-2005": 2003,
    "2006-2012": 2009,
    "2013-2021": 2017,
    "après 2021": 2022,
    "aprÃ¨s 2021": 2022,
}


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

# Ces fonctions utilitaires sont utilisées pour normaliser les valeurs textuelles, mapper les valeurs catégorielles à des entiers, imputer les valeurs manquantes de "annee_construction" à partir de "periode_construction", nettoyer les valeurs de "type_generateur_n1_ecs_n1" en remplaçant les valeurs spécifiques par des catégories plus générales, et pour supprimer les outliers des features numériques en utilisant la méthode de l'IQR. Ces fonctions sont utilisées dans les différentes étapes du prétraitement des données dans la classe ProductionPreprocessor.
def normalize_text(value) -> str: # Cette fonction prend une valeur en entrée et la normalise pour faciliter le mapping des valeurs catégorielles à des entiers. Si la valeur est manquante (NA), elle retourne "unknown". Sinon, elle convertit la valeur en une chaîne de caractères, la met en minuscules, et utilise unicodedata.normalize pour convertir les caractères accentués en leurs équivalents non accentués. Ensuite, elle supprime les caractères de combinaison (comme les accents) et les espaces superflus, et retourne la chaîne normalisée. Cela permet de standardiser les valeurs textuelles avant de les encoder en valeurs numériques.
    if pd.isna(value):
        return "unknown"
    normalized = unicodedata.normalize("NFKD", str(value).lower())
    return "".join(c for c in normalized if not unicodedata.combining(c)).strip()


def map_categorical(series: pd.Series, mapping: dict[str, int], default: int = 0): # Cette fonction prend une série pandas, un dictionnaire de mapping, et une valeur par défaut. Elle normalise les valeurs de la série en utilisant la fonction normalize_text, puis mappe les valeurs normalisées à des entiers en utilisant le dictionnaire de mapping. Si une valeur normalisée ne correspond à aucune clé du mapping, elle est mappée à la valeur par défaut (par défaut 0). Enfin, la série mappée est convertie en type float et retournée. Cette fonction est utilisée pour encoder les features catégorielles en valeurs numériques dans la méthode _transform_encode de la classe ProductionPreprocessor.
    return series.map(lambda v: mapping.get(normalize_text(v), default)).astype(float)


def impute_annee_construction(df: pd.DataFrame) -> pd.DataFrame: # Cette fonction prend un DataFrame en entrée et impute les valeurs manquantes de la colonne "annee_construction" à partir de la colonne "periode_construction". Elle crée une copie du DataFrame pour éviter de modifier l'original, puis crée un masque pour identifier les lignes où "annee_construction" est manquante et "periode_construction" n'est pas manquante. Pour ces lignes, elle mappe les valeurs de "periode_construction" à des années en utilisant le dictionnaire MAPPING_PERIODE_TO_ANNEE, et remplit les valeurs manquantes de "annee_construction" avec les années mappées. Si une valeur de "periode_construction" ne correspond à aucune clé du mapping, elle laisse la valeur de "annee_construction" inchangée (grâce à fillna). Enfin, elle retourne le DataFrame modifié. 
    df = df.copy()
    if "periode_construction" in df.columns:
        mask = df["annee_construction"].isna() & df["periode_construction"].notna() # Cette ligne crée un masque booléen pour identifier les lignes du DataFrame où la colonne "anne
        df.loc[mask, "annee_construction"] = ( # Cette ligne utilise le masque pour sélectionner les lignes où "annee_construction" est manquante et "periode_construction" n'est pas manquante, puis mappe les valeurs de "periode_construction" à des années en utilisant le dictionnaire MAPPING_PERIODE_TO_ANNEE. Les valeurs mappées sont utilisées pour remplir les valeurs manquantes de "annee_construction". Si une valeur de "periode_construction" ne correspond à aucune clé du mapping, la valeur de "annee_construction" reste inchangée grâce à fillna.
            df.loc[mask, "periode_construction"] # Cette partie sélectionne les valeurs de "periode_construction" pour les lignes où "annee_construction" est manquante et "periode_construction" n'est pas manquante, en utilisant le masque créé précédemment.
            .map(MAPPING_PERIODE_TO_ANNEE) # Cette partie mappe les valeurs de "periode_construction" sélectionnées à des années en utilisant le dictionnaire MAPPING_PERIODE_TO_ANNEE. Si une valeur de "periode_construction" ne correspond à aucune clé du mapping, elle sera mappée à NaN.
            .fillna(df["annee_construction"]) # Cette partie
        )
    return df # Enfin, la fonction retourne le DataFrame modifié avec les valeurs imputées pour "annee_construction" là où c'était possible.


def clean_type_generateur(series: pd.Series) -> pd.Series: # Cette fonction prend une série pandas en entrée et nettoie les valeurs de la colonne "type_generateur_n1_ecs_n1". Elle remplace les valeurs spécifiques définies dans le dictionnaire MAPPING_TYPE_GENERATEUR par des catégories plus générales, puis remplit les valeurs manquantes avec "Système de production d'ecs non électrique". Cela permet de standardiser les valeurs de cette colonne avant de les encoder en valeurs numériques dans la méthode _transform_encode de la classe ProductionPreprocessor.
    return series.replace(MAPPING_TYPE_GENERATEUR).fillna( # remplace les valeurs spécifiques de "type_generateur_n1_ecs_n1" définies dans le dictionnaire MAPPING_TYPE_GENERATEUR par des catégories plus générales. Par exemple, si une valeur de "type_generateur_n1_ecs_n1" correspond à une clé du mapping, elle sera remplacée par la valeur associée dans le mapping. Si une valeur ne correspond à aucune clé du mapping, elle restera inchangée.
        "Système de production d'ecs non électrique" # remplit les valeurs manquantes de "type_generateur_n1_ecs_n1" avec la catégorie "Système de production d'ecs non électrique". Cela signifie que si une valeur de "type_generateur_n1_ecs_n1" est manquante (NA), elle sera remplacée par cette catégorie, ce qui permet de traiter les valeurs manquantes de manière cohérente lors de l'encodage en valeurs numériques.
    )


def remove_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame: # prend un DataFrame et une liste de colonnes numériques, et supprime les outliers de ces colonnes en utilisant la méthode de l'IQR (Interquartile Range). Pour chaque colonne spécifiée, elle calcule le premier quartile (Q1) et le troisième quartile (Q3), puis calcule l'IQR comme la différence entre Q3 et Q1. Ensuite, elle définit les limites inférieure et supérieure pour les valeurs acceptables comme étant respectivement Q1 - 1.5 * IQR et Q3 + 1.5 * IQR. Enfin, elle filtre le DataFrame pour ne conserver que les lignes où les valeurs de la colonne sont comprises entre ces limites, ce qui permet de supprimer les outliers. La fonction retourne le DataFrame filtré.
    df = df.copy() # crée une copie du DataFrame d'entrée pour éviter de modifier l'original. Cela permet de travailler sur une version modifiée du DataFrame sans affecter les données d'origine, ce qui est une bonne pratique pour éviter des effets secondaires inattendus.
    for col in columns: 
        Q1 = df[col].quantile(0.25) # calcule le premier quartile (Q1) de la colonne spécifiée. Le premier quartile est la valeur en dessous de laquelle se trouvent 25% des données de la colonne.
        Q3 = df[col].quantile(0.75) # 
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df


# ============================================================
# 3. PREPROCESSEUR PRINCIPAL
# ============================================================

# La classe ProductionPreprocessor est le préprocesseur principal qui encapsule toutes les étapes de nettoyage, d'imputation, d'encodage et de mise à l'échelle des données. Elle suit la structure classique d'un préprocesseur de machine learning avec les méthodes fit, transform et fit_transform. La méthode fit est utilisée pour ajuster le préprocesseur aux données d'entraînement, la méthode transform est utilisée pour transformer les données (d'entraînement ou de test) en utilisant les paramètres appris lors du fit, et la méthode fit_transform combine les deux étapes pour un usage plus pratique. Les étapes internes sont organisées en méthodes privées (_clean_raw, _fit_missing_values, _transform_missing_values, _fit_encode, _transform_encode) pour une meilleure modularité et lisibilité du code.
class ProductionPreprocessor:
    def __init__(self): # Le constructeur de la classe initialise les attributs nécessaires pour le préprocesseur. Il crée un objet StandardScaler pour la mise à l'échelle des données numériques, un dictionnaire pour stocker les valeurs de remplissage des features numériques, un dictionnaire pour stocker le mapping des valeurs de "type_generateur_n1_ecs_n1" à des entiers, et une liste des noms des features utilisées dans le modèle (TOP_FEATURES). Ces attributs sont utilisés dans les différentes étapes du prétraitement des données.
        self.scaler = StandardScaler()
        self.numeric_fill_values = {}
        self.generator_map = {}
        self.feature_names = TOP_FEATURES.copy()

    def fit(self, X): # La méthode fit prend en entrée un DataFrame X et ajuste le préprocesseur aux données d'entraînement. Elle effectue les étapes suivantes : elle nettoie les données brutes en utilisant la méthode _clean_raw, elle remplit les valeurs manquantes en utilisant la méthode _fit_missing_values, elle encode les features catégorielles en utilisant la méthode _fit_encode, puis elle ajuste le scaler aux données encodées. Enfin, elle retourne l'instance du préprocesseur ajusté (self) pour permettre un chaînage des méthodes.
        X = self._clean_raw(X) # Cette ligne nettoie les données brutes en utilisant la méthode _clean_raw, qui effectue des transformations spécifiques pour nettoyer les valeurs de "type_generateur_n1_ecs_n1" et imputer les valeurs manquantes de "annee_construction" à partir de "periode_construction". Cela permet de préparer les données avant de remplir les valeurs manquantes et d'encoder les features catégorielles.
        X_filled = self._fit_missing_values(X) # Cette ligne
        X_encoded = self._fit_encode(X_filled) # Cette ligne encode les features catégorielles en utilisant la méthode _fit_encode, qui mappe les valeurs de "type_generateur_n1_ecs_n1" à des entiers et prépare le mapping pour cette feature. Cela permet de convertir les features catégorielles en format numérique, ce qui est nécessaire pour ajuster le scaler et entraîner les modèles de machine learning.
        self.scaler.fit(X_encoded) # Cette ligne ajuste le scaler aux données encodées en utilisant la méthode fit de l'objet StandardScaler. Cela calcule la moyenne et l'écart type des features numériques dans les données encodées, ce qui permet de standardiser les données lors de la transformation ultérieure. L'ajustement du scaler est une étape importante pour garantir que les features numériques sont mises à l'échelle de manière appropriée avant d'être utilisées dans les modèles de machine learning.
        return self #

    def transform(self, X): # La méthode transform prend en entrée un DataFrame X et transforme les données en utilisant les paramètres appris lors du fit. Elle effectue les étapes suivantes : elle nettoie les données brutes en utilisant la méthode _clean_raw, elle remplit les valeurs manquantes en utilisant la méthode _transform_missing_values, elle encode les features catégorielles en utilisant la méthode _transform_encode, puis elle met à l'échelle les données numériques en utilisant le scaler ajusté lors du fit. Enfin, elle retourne un DataFrame transformé avec les mêmes index que l'entrée et les colonnes correspondant aux features utilisées dans le modèle (TOP_FEATURES).
        X = self._clean_raw(X)
        X_filled = self._transform_missing_values(X)
        X_encoded = self._transform_encode(X_filled)
        X_scaled = self.scaler.transform(X_encoded)
        return pd.DataFrame(X_scaled, columns=X_encoded.columns, index=X.index)

    def fit_transform(self, X): # La méthode fit_transform combine les étapes de fit et de transform pour un usage plus pratique. Elle prend en entrée un DataFrame X, ajuste le préprocesseur aux données d'entraînement en appelant la méthode fit, puis transforme les données en appelant la méthode transform. Enfin, elle retourne un DataFrame transformé avec les mêmes index que l'entrée et les colonnes correspondant aux features utilisées dans le modèle (TOP_FEATURES). Cette méthode est utile lorsque l'on souhaite ajuster le préprocesseur et transformer les données en une seule étape, par exemple lors de la préparation des données d'entraînement.
        self.fit(X)
        return self.transform(X)

    # -------------------------
    # Étapes internes
    # -------------------------

    def _clean_raw(self, X): # La méthode _clean_raw prend en entrée un DataFrame X et effectue des transformations spécifiques pour nettoyer les données brutes. Elle crée une copie du DataFrame pour éviter de modifier l'original, puis elle nettoie les valeurs de la colonne "type_generateur_n1_ecs_n1" en utilisant la fonction clean_type_generateur, qui remplace les valeurs spécifiques par des catégories plus générales et remplit les valeurs manquantes avec "Système de production d'ecs non électrique". Ensuite, elle impute les valeurs manquantes de la colonne "annee_construction" à partir de la colonne "periode_construction" en utilisant la fonction impute_annee_construction. Enfin, elle retourne le DataFrame nettoyé.
        X = X.copy()
        X["type_generateur_n1_ecs_n1"] = clean_type_generateur(
            X["type_generateur_n1_ecs_n1"]
        )
        X = impute_annee_construction(X)
        return X

    def _fit_missing_values(self, X): # La méthode _fit_missing_values prend en entrée un DataFrame X et remplit les valeurs manquantes des features numériques et catégorielles. Pour chaque feature numérique, elle convertit les valeurs
        X = X.copy()
        for col in NUMERIC_FEATURES:
            numeric = pd.to_numeric(X[col], errors="coerce")
            fill_value = float(numeric.mean()) if not numeric.dropna().empty else 0.0
            self.numeric_fill_values[col] = fill_value
            X[col] = numeric.fillna(fill_value)
        for col in CATEGORICAL_FEATURES:
            X[col] = X[col].fillna("unknown")
        return X

    def _transform_missing_values(self, X): # La méthode _transform_missing_values prend en entrée un DataFrame X et remplit les valeurs manquantes des features numériques et catégorielles en utilisant les valeurs de remplissage apprises lors du fit. Pour chaque feature numérique, elle convertit les valeurs en type numérique, remplace les valeurs manquantes par la valeur de remplissage correspondante (apprise lors du fit), et pour chaque feature catégorielle, elle remplace les valeurs manquantes par "unknown". Enfin, elle retourne le DataFrame avec les valeurs manquantes remplies.
        X = X.copy()
        for col in NUMERIC_FEATURES:
            fill_value = self.numeric_fill_values.get(col, 0.0)
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(fill_value)
        for col in CATEGORICAL_FEATURES:
            X[col] = X[col].fillna("unknown")
        return X

    def _fit_encode(self, X): # La méthode _fit_encode prend en entrée un DataFrame X et encode les features catégorielles en utilisant les mappings définis dans la classe. Elle mappe les valeurs de "etiquette_dpe", "type_batiment" et "qualite_isolation_enveloppe" à des entiers en utilisant les dictionnaires ETIQUETTE_MAP, TYPE_BATIMENT_MAP et QUALITE_ISO_MAP respectivement. Pour la feature "type_generateur_n1_ecs_n1", elle normalise les valeurs textuelles, puis crée un mapping des valeurs uniques à des entiers (en ignorant la valeur "unknown"). Ce mapping est stocké dans l'attribut self.generator_map pour être utilisé lors de la transformation des données. Enfin, elle retourne un DataFrame contenant uniquement les features sélectionnées pour le modèle (TOP_FEATURES) avec les valeurs encodées en type float.
        generator_values = X["type_generateur_n1_ecs_n1"].map(normalize_text)
        self.generator_map = {
            val: i + 1
            for i, val in enumerate(sorted(generator_values.dropna().unique()))
            if val != "unknown"
        }
        return self._transform_encode(X)

    def _transform_encode(self, X): # La méthode _transform_encode prend en entrée un DataFrame X et encode les features catégorielles en utilisant les mappings définis dans la classe. Elle mappe les valeurs de "etiquette_dpe", "type_batiment" et "qualite_isolation_enveloppe" à des entiers en utilisant les dictionnaires ETIQUETTE_MAP, TYPE_BATIMENT_MAP et QUALITE_ISO_MAP respectivement. Pour la feature "type_generateur_n1_ecs_n1", elle normalise les valeurs textuelles, puis mappe les valeurs normalisées à des entiers en utilisant le mapping appris lors du fit (self.generator_map). Enfin, elle retourne un DataFrame contenant uniquement les features sélectionnées pour le modèle (TOP_FEATURES) avec les valeurs encodées en type float.
        X = X.copy()
        X["etiquette_dpe"] = map_categorical(X["etiquette_dpe"], ETIQUETTE_MAP)
        X["type_batiment"] = map_categorical(
            X["type_batiment"], TYPE_BATIMENT_MAP, default=2
        )
        X["qualite_isolation_enveloppe"] = map_categorical(
            X["qualite_isolation_enveloppe"], QUALITE_ISO_MAP
        )

        X["type_generateur_n1_ecs_n1"] = (
            X["type_generateur_n1_ecs_n1"]
            .map(normalize_text)
            .map(lambda v: self.generator_map.get(v, 0))
            .astype(float)
        )

        return X[TOP_FEATURES].astype(float)


# ============================================================
# 4. PIPELINE COMPLET
# ============================================================

# La fonction preprocess_pipeline combine toutes les étapes de prétraitement en un pipeline complet. Elle prend en entrée les features (X) et la cible (y), ainsi qu'un paramètre optionnel remove_outliers pour indiquer si les outliers doivent être supprimés. Elle vérifie d'abord que toutes les colonnes nécessaires sont présentes dans X, puis supprime les outliers des features numériques si remove_outliers est True. Ensuite, elle divise les données en ensembles d'entraînement et de test en utilisant train_test_split, ajuste le préprocesseur aux données d'entraînement, transforme les ensembles d'entraînement et de test, et retourne les ensembles transformés ainsi que le préprocesseur ajusté.
def preprocess_pipeline(X, y, remove_outliers=True):
    missing = [col for col in TOP_FEATURES if col not in X.columns] # Cette ligne crée une liste des colonnes manquantes en comparant les colonnes présentes dans le DataFrame X avec la liste des features sélectionnées pour le modèle (TOP_FEATURES). Si une colonne de TOP_FEATURES n'est pas présente dans X, elle est ajoutée à la liste missing. Cela permet de vérifier que toutes les colonnes nécessaires sont présentes avant de procéder au prétraitement.
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    if remove_outliers: # Cette ligne vérifie si le paramètre remove_outliers est True. Si c'est le cas, elle appelle la fonction remove_outliers_iqr pour supprimer les outliers des features numériques dans le DataFrame X. Les outliers sont définis comme les valeurs qui se trouvent en dehors de l'intervalle interquartile (IQR) pour chaque feature numérique. Après avoir supprimé les outliers, elle met à jour le DataFrame y pour ne conserver que les lignes correspondant aux index restants dans X, afin de maintenir la cohérence entre les features et la cible.
        X = remove_outliers_iqr(X, NUMERIC_FEATURES)
        y = y.loc[X.index]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    preprocessor = ProductionPreprocessor() # Cette ligne crée une instance de la classe ProductionPreprocessor, qui encapsule toutes les étapes de nettoyage, d'imputation, d'encodage et de mise à l'échelle des données. Cette instance sera utilisée pour ajuster le préprocesseur aux données d'entraînement et transformer les ensembles d'entraînement et de test.

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor
