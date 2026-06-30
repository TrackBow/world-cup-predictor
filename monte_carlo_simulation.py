import os
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from src.data_loader import download_data, OUTPUT_PATH
from src.features import compute_elo_and_features
from src.model import train_prediction_model

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

PROCESSED_PATH = os.path.join("data", "processed", "cleaned_matches.csv")
NUM_SIMULATIONS = 10000

def get_teams_stats_dict(df, teams):
    stats_dict = {}
    for team in teams:
        team_data = df[(df["home_team"] == team) | (df["away_team"] == team)].sort_values(by="date").tail(1)
        if not team_data.empty:
            row = team_data.iloc[0]
            if row["home_team"] == team:
                stats_dict[team] = np.array([row["home_elo"], row["home_form"], row["home_goals_avg"], row["home_conceded_avg"]])
            else:
                stats_dict[team] = np.array([row["away_elo"], row["away_form"], row["away_goals_avg"], row["away_conceded_avg"]])
        else:
            stats_dict[team] = np.array([1500.0, 0.0, 1.0, 1.0])
    return stats_dict

def simulate_fast_match(model, scaler, stats_dict, team1, team2):
    t1_stats = stats_dict[team1]
    t2_stats = stats_dict[team2]
    
    elo_diff = t1_stats[0] - t2_stats[0]
    form_diff = t1_stats[1] - t2_stats[1]
    
    raw_features = np.array([[elo_diff, form_diff, t1_stats[2], t2_stats[2], t1_stats[3], t2_stats[3]]])
    features_scaled = scaler.transform(raw_features)
    prob = model.predict_proba(features_scaled)[0]
    
    p_team2, p_team1, p_draw = prob[0], prob[1], prob[2]
    
    total_back = p_team1 + p_team2
    p_team1_final = p_team1 + (p_draw * (p_team1 / total_back))
    
    return team1 if random.random() <= p_team1_final else team2

def simulate_full_tournament_fast(model, scaler, stats_dict, round_of_32):
    stades = defaultdict(str)
    
    # 1/16
    r16_teams = []
    for i in range(0, len(round_of_32), 2):
        t1, t2 = round_of_32[i], round_of_32[i+1]
        winner = simulate_fast_match(model, scaler, stats_dict, t1, t2)
        stades[t1 if winner == t2 else t2] = "1/16 F"
        r16_teams.append(winner)
        
    # 1/8
    quarter_teams = []
    for i in range(0, len(r16_teams), 2):
        t1, t2 = r16_teams[i], r16_teams[i+1]
        winner = simulate_fast_match(model, scaler, stats_dict, t1, t2)
        stades[t1 if winner == t2 else t2] = "1/8 F"
        quarter_teams.append(winner)
        
    # Quarts
    semi_teams = []
    for i in range(0, len(quarter_teams), 2):
        t1, t2 = quarter_teams[i], quarter_teams[i+1]
        winner = simulate_fast_match(model, scaler, stats_dict, t1, t2)
        stades[t1 if winner == t2 else t2] = "Quart F"
        semi_teams.append(winner)
        
    # Demis
    final_teams = []
    for i in range(0, len(semi_teams), 2):
        t1, t2 = semi_teams[i], semi_teams[i+1]
        winner = simulate_fast_match(model, scaler, stats_dict, t1, t2)
        stades[t1 if winner == t2 else t2] = "Demi F"
        final_teams.append(winner)
        
    # Finale
    champion = simulate_fast_match(model, scaler, stats_dict, final_teams[0], final_teams[1])
    stades[final_teams[1] if champion == final_teams[0] else final_teams[0]] = "Finale"
    stades[champion] = "Champion"
    
    return stades

def main():
    # Génération automatique des données si absentes
    if not os.path.exists(PROCESSED_PATH):
        download_data()
        print("Génération de la base de données enrichie...")
        df = pd.read_csv(OUTPUT_PATH).dropna(subset=["home_score", "away_score"])
        df_features = compute_elo_and_features(df)
        os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
        df_features.to_csv(PROCESSED_PATH, index=False)
    else:
        df_features = pd.read_csv(PROCESSED_PATH)
        
    df_features["date"] = pd.to_datetime(df_features["date"])
    model, scaler = train_prediction_model(df_features)
    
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
    
    print("Mise en cache vectorisée des statistiques (NumPy)...")
    stats_dict = get_teams_stats_dict(df_features, round_of_32)
    
    results = {team: defaultdict(int) for team in round_of_32}
    
    print(f"Lancement de {NUM_SIMULATIONS} simulations de Monte-Carlo...")
    for sim in range(NUM_SIMULATIONS):
        stades = simulate_full_tournament_fast(model, scaler, stats_dict, round_of_32)
        for team, stade in stades.items():
            results[team][stade] += 1
            
    summary_data = []
    for team, counts in results.items():
        summary_data.append({
            "Pays": team,
            "1/16 F (%)": (counts["1/16 F"] / NUM_SIMULATIONS) * 100,
            "1/8 F (%)": (counts["1/8 F"] / NUM_SIMULATIONS) * 100,
            "Quart F (%)": (counts["Quart F"] / NUM_SIMULATIONS) * 100,
            "Demi F (%)": (counts["Demi F"] / NUM_SIMULATIONS) * 100,
            "Finale (%)": (counts["Finale"] / NUM_SIMULATIONS) * 100,
            "Champion (%)": (counts["Champion"] / NUM_SIMULATIONS) * 100,
        })
        
    df_res = pd.DataFrame(summary_data)
    df_res = df_res.sort_values(by="Champion (%)", ascending=False).reset_index(drop=True)
    
    print("\n=========================================================================")
    print(f"          RÉSULTATS DE LA SIMULATION DE MONTE-CARLO ({NUM_SIMULATIONS} runs)          ")
    print("=========================================================================")
    pd.set_option('display.float_format', lambda x: '%.2f%%' % x)
    print(df_res.to_string(index=False))

if __name__ == "__main__":
    main()