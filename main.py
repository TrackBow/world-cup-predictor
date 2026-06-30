import os
import pandas as pd
from src.data_loader import download_data, OUTPUT_PATH
from src.features import compute_elo_and_features
from src.model import train_prediction_model, predict_match

PROCESSED_PATH = os.path.join("data", "processed", "cleaned_matches.csv")

def main():
    download_data()
    
    print("Chargement des données brutes...")
    df = pd.read_csv(OUTPUT_PATH)
    df = df.dropna(subset=["home_score", "away_score"])
    
    print("Calcul des classements Elo et des statistiques récentes (buts, formes)...")
    df_features = compute_elo_and_features(df)
    
    print("Sauvegarde de la base de données enrichie...")
    os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
    df_features.to_csv(PROCESSED_PATH, index=False)
    
    model, scaler = train_prediction_model(df_features)
    
    round_of_32 = [
        "Germany", "Paraguay",
        "France", "Sweden",
        "South Africa", "Canada",
        "Netherlands", "Morocco",
        "Portugal", "Croatia",
        "Spain", "Austria",
        "USA", "Bosnia and Herzegovina",
        "Belgium", "Senegal",
        "Brazil", "Japan",
        "Ivory Coast", "Norway",
        "Mexico", "Ecuador",
        "England", "DR Congo",
        "Argentina", "Cape Verde",
        "Australia", "Egypt",
        "Switzerland", "Algeria",
        "Colombia", "Ghana"
    ]
    
    print("\nStructure du modèle prête.")
    print(f"Nombre d'équipes chargées pour la simulation : {len(round_of_32)}")

if __name__ == "__main__":
    main()