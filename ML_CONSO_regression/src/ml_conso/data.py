#imports de Path pour manipuler les chemins des fichiers
#imports de la biblithèque panda pour la manipulation des donnees 
from pathlib import Path 
import pandas as pd
#définition de la racine du projet, parents permet de remonter de deux niveaux dans l'arborescence : niveaux parnts +2
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILENAME = "Merge_conso_meteo_soleil_090426.csv" #nom du fichier

#fonction qui charge les données depuis le fichier d'origine csv local
def load_data(csv_path: str | Path | None = None) -> pd.DataFrame:
 
#si le chemin n'existe pas, le fichier par défaut défini dans DATA_FILENAME est utilisé
#levée d'erreur de le fichier n'existe pas
    if csv_path is None:
        csv_path = PROJECT_ROOT / DATA_FILENAME
    else:
        csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")
#Lecture des fichiers avec pandas : le fichier est transformé en Data Frame
    df = pd.read_csv(csv_path)

    return df
