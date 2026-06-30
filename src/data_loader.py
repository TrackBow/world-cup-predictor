import os
import requests

DATA_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
OUTPUT_PATH = os.path.join("data", "raw", "international_results.csv")

def download_data():
    """Télécharge le fichier des résultats internationaux si non présent."""
    if os.path.exists(OUTPUT_PATH):
        print(f"Le fichier existe déjà : {OUTPUT_PATH}")
        return
    
    print("Téléchargement des données de matchs internationaux...")
    try:
        response = requests.get(DATA_URL)
        response.raise_for_status()
        
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            f.write(response.text)
        print(f"Téléchargement réussi ! Fichier sauvegardé dans : {OUTPUT_PATH}")
        
    except Exception as e:
        print(f"Erreur lors du téléchargement : {e}")

if __name__ == "__main__":
    download_data()