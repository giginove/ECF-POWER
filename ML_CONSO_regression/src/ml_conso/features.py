#imports de train_test_split pour les données d'entrainement et de Standardscaler pour la standardisation
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#création de la variable cible à partir de la consommation éléctrique Conso_MWH écrêté.
def create_target(df: pd.DataFrame) -> pd.DataFrame:
#conversion de la colonne date en format date
    df["Date"] = pd.to_datetime(df["Date"])
#creéation des variables temporelles : jour / semaine / annee à partir de la date
    df["jour_semaine"] = df["Date"].dt.day_name()
    df["semaine_annee"] = df["Date"].dt.isocalendar().week
    df["annee"] = df["Date"].dt.year
#création d'une copie de Conso_MWH_ecrete
    df["Conso_MWH_ecrete"] = df["Conso_MWH"]
    jours_semaine = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
#boucle sur les semaines pour calculer la moyenne de la consommation pour chaque semaines
    for annee in df["annee"].unique():
        for semaine in range(1, 54):
            mask = (df["annee"] == annee) & (df["semaine_annee"] == semaine)

            df_week = df[mask]

            if df_week.empty:
                continue

            moyenne_semaine = df_week[df_week["jour_semaine"].isin(jours_semaine)][
                "Conso_MWH"
            ].mean()
#récuperation de la conso dimanche
            dimanche = df_week[df_week["jour_semaine"] == "Sunday"]["Conso_MWH"]
#récuperation de la conso samedi 
            samedi = df_week[df_week["jour_semaine"] == "Saturday"]["Conso_MWH"]

            if dimanche.empty or samedi.empty:
                continue
#calcul de l'écart entre la moyenne des jours ouvrés et la consommation du dimanche
            delta = moyenne_semaine - dimanche.iloc[0]
#séléction des jours ouvrés de la semaine
            mask_jours = mask & df["jour_semaine"].isin(jours_semaine)
#correction de la consommation des jours ouvrés de la semaine
            df.loc[mask_jours, "Conso_MWH_ecrete"] = (
                df.loc[mask_jours, "Conso_MWH"] - delta
            )
#remplacement de la consommation du samedi par la moyenne de la consommation écrétée de la semaine. 
# Autrement les valeurs du samedi était trop élévée (pic de consommation irréel) par rapport à la totalité de la semaine
            mask_samedi = mask & (df["jour_semaine"] == "Saturday")

            df.loc[mask_samedi, "Conso_MWH_ecrete"] = df.loc[
                mask, "Conso_MWH_ecrete"
            ].mean()
#création de la moyenne annuelle
    annual_mean = df.groupby("annee")["Conso_MWH_ecrete"].transform("mean")
#création de la target 
#elle represente l'écart / la variation de la consommation par rapport à la moyennne annuelle
    df["evo_conso"] = (df["Conso_MWH_ecrete"] - annual_mean) / annual_mean
    return df

#liste des variables explicatives séléctionnées pour le modèle
FEATURES = [
    "DUREE_ENSOLEILLEMENT",
    "MOYENNE_TEMP_HORAIRES_SA_PONDEREE",
    "TEMP_MAX_SA",
    "MOYENNE_HUMIDITES_RELATIVES_HORAIRES",
    "TEMP_MIN_SOUS_ABRI",
]
#nom / définition de la variable cible
TARGET = "evo_conso"

#selection uniquement des variables explicatives retenues et de la target/variable cible
def select_features(df):
    df = create_target(df)
    selected_columns = FEATURES + [TARGET]

    df = df[selected_columns]

    return df

#construit les matrices X avec les variables choisies et la target et le matrice y 
def build_features(df: pd.DataFrame):
   

    df = df.copy()
    if TARGET not in df.columns:
        df = create_target(df)

    excluded_columns = {
        "Date",
        "Conso_MWH",
        "Conso_MWH_ecrete",
        "jour_semaine",
        "semaine_annee",
        "annee",
        TARGET,
        "evo_conso_scaled",
    }

    X = df.drop(columns=[column for column in excluded_columns if column in df.columns])
    #chaque département devient variable binaire, avec l'encodage one hot encoder de la colonne
    X = pd.get_dummies(X, columns=["CODE_DEPARTEMENT"], drop_first=False)
    #transformation des toutes les variables en float
    X = X.select_dtypes(include=["number", "bool"]).astype(float)
    #remplaement des valeurs nuls par 0
    X = X.fillna(X.median()).fillna(0)
    #standardisation des données
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X), columns=X.columns, index=X.index
    ).fillna(0)
    #standardisation de la target evo_conso, transformation de la cible en série pandas
    scaler_target = StandardScaler()
    y_scaled_values = scaler_target.fit_transform(df[[TARGET]]).ravel()
    y = pd.Series(y_scaled_values, index=df.index, name="evo_conso_scaled")

    return X_scaled, y, scaler, scaler_target, X_scaled.columns.tolist()

#séparation du jeu des données en données d'entrainement et données de test
def split_data(df):
    #enlevement de la target et sépration des variables cibles
    X = df.drop(columns=[TARGET])

    y = df[TARGET]
#separation 80% pour le jeu de données entrainement, 20% pour les données test
#random state reproductible permet d'obtenir toujours la même séparation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test
