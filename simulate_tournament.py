import os
import random
import pandas as pd
from src.model import train_prediction_model, predict_match_prob

PROCESSED_PATH = os.path.join("data", "processed", "cleaned_matches.csv")

def simulate_single_match(model, scaler, df, team1, team2):
    """Simule un match sec et renvoie le vainqueur."""
    prob = predict_match_prob(model, scaler, df, team1, team2, neutral=True)
    
    if prob is None:
        return random.choice([team1, team2])
    
    p_team2 = prob[0] # Index 0 : Victoire Extérieur / Équipe 2
    p_team1 = prob[1] # Index 1 : Victoire Domicile / Équipe 1
    p_draw  = prob[2] # Index 2 : Match Nul
    
    total_back = p_team1 + p_team2
    p_team1_final = p_team1 + (p_draw * (p_team1 / total_back))
    
    draw = random.random()
    if draw <= p_team1_final:
        return team1
    else:
        return team2

def run_bracket(model, scaler, df, teams, round_name):
    """Simule un tour complet et affiche les résultats."""
    print(f"\n--- SIMULATION : {round_name} ---")
    next_round_teams = []
    
    for i in range(0, len(teams), 2):
        t1 = teams[i]
        t2 = teams[i+1]
        winner = simulate_single_match(model, scaler, df, t1, t2)
        print(f"  {t1} vs {t2} -> Vainqueur : **{winner}**")
        next_round_teams.append(winner)
        
    return next_round_teams

def main():
    if not os.path.exists(PROCESSED_PATH):
        print("Veuillez d'abord lancer main.py pour générer les données.")
        return
        
    df_features = pd.read_csv(PROCESSED_PATH)
    model, scaler = train_prediction_model(df_features)
    
    # Équipes qualifiées basées sur l'état actuel (2026)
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
    
    r16 = run_bracket(model, scaler, df_features, round_of_32, "1/16èmes de Finale")
    quarter = run_bracket(model, scaler, df_features, r16, "1/8èmes de Finale")
    semi = run_bracket(model, scaler, df_features, quarter, "Quarts de Finale")
    final = run_bracket(model, scaler, df_features, semi, "Demi-Finales")
    
    print("\n==========================================")
    print("                 FINALE                   ")
    print(f"        {final[0]}  vs  {final[1]}        ")
    print("==========================================")
    
    champion = simulate_single_match(model, scaler, df_features, final[0], final[1])
    print(f"\n Vainqueur du Tournoi : CHER {champion} ")

if __name__ == "__main__":
    main()