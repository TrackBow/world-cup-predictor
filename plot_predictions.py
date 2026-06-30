import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import monte_carlo_simulation

PROCESSED_PATH = os.path.join("data", "processed", "cleaned_matches.csv")

if __name__ == "__main__":
    if not os.path.exists(PROCESSED_PATH):
        print("Veuillez d'abord générer les données avec main.py.")
        sys.exit()
        
    print("Récupération des données et lancement des simulations visuelles...")
    
    df_features = pd.read_csv(PROCESSED_PATH)
    df_features["date"] = pd.to_datetime(df_features["date"])
    model, scaler = monte_carlo_simulation.train_prediction_model(df_features)
    
    round_of_32 = [
        "Germany", "Paraguay", "France", "Sweden",
        "South Africa", "Canada", "Netherlands", "Morocco",
        "Portugal", "Croatia", "Spain", "Austria",
        "USA", "Bosnia and Herzegovina", "Belgium", "Senegal",
        "Brazil", "Japan", "Ivory Coast", "Norway",
        "Mexico", "Ecuador", "England", "DR Congo",
        "Argentina", "Cape Verde", "Australia", "Egypt",
        "Switzerland", "Algeria", "Colombia", "Ghana"
    ]
    
    stats_dict = monte_carlo_simulation.get_teams_stats_dict(df_features, round_of_32)
    results = {team: defaultdict(int) for team in round_of_32}
    
    for sim in range(2000): 
        stades = monte_carlo_simulation.simulate_full_tournament_fast(model, scaler, stats_dict, round_of_32)
        for team, stade in stades.items():
            results[team][stade] += 1
            
    summary_data = []
    for team, counts in results.items():
        summary_data.append({
            "Pays": team,
            "Champion (%)": (counts["Champion"] / 2000) * 100
        })
        
    df_res = pd.DataFrame(summary_data).sort_values(by="Champion (%)", ascending=False).reset_index(drop=True)

    # --- CONFIGURATION DU GRAPHIQUE ---
    plt.figure(figsize=(12, 8))
    sns.set_theme(style="whitegrid")
    
    palette = sns.color_palette("Spectral", len(df_res))
    
    ax = sns.barplot(
        x="Champion (%)", 
        y="Pays", 
        data=df_res, 
        palette=palette,
        hue="Pays",
        legend=False
    )
    
    for p in ax.patches:
        width = p.get_width()
        if width > 0.1:
            ax.text(
                width + 0.3, 
                p.get_y() + p.get_height()/2, 
                f"{width:.1f}%", 
                va="center", 
                ha="left", 
                fontsize=10, 
                weight="bold"
            )
            
    plt.title("Chances de remporter la Coupe du Monde 2026 (%)\nSimulation de Monte-Carlo (Niveau Elo & Forme récente)", fontsize=14, weight="bold", pad=15)
    plt.xlabel("Probabilité de victoire finale", fontsize=12, weight="bold")
    plt.ylabel("Nations qualifiées (1/16es)", fontsize=12, weight="bold")
    
    plt.tight_layout()
    
    output_img = os.path.join("data", "processed", "chances_victoire.png")
    os.makedirs(os.path.dirname(output_img), exist_ok=True)
    plt.savefig(output_img, dpi=300)
    print(f"\nGraphique sauvegardé avec succès dans : {output_img}")
    plt.show()