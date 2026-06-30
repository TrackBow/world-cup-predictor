import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

FEATURES = ["elo_diff", "form_diff", "home_goals_avg", "away_goals_avg", "home_conceded_avg", "away_conceded_avg"]

def train_prediction_model(df):
    df["date"] = pd.to_datetime(df["date"])
    df_model = df[df["date"] >= "2014-01-01"].copy()
    
    X = df_model[FEATURES] 
    y = df_model["result"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Entraînement du modèle standardisé sur {len(X_train)} matchs...")
    
    model = LogisticRegression(max_iter=500)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    print("\n=== ÉVALUATION DU MODÈLE NORMALISÉ ===")
    print(f"Précision globale (Accuracy) : {accuracy_score(y_test, y_pred):.2%}")
    print("\nRapport détaillé de classification :")
    print(classification_report(y_test, y_pred, target_names=["Défaite Dom (0)", "Victoire Dom (1)", "Match Nul (2)"], zero_division=0))
    
    return model, scaler

def predict_match_prob(model, scaler, df, home_team, away_team, neutral=True):
    """Calcule et renvoie les probabilités pures [prob_ext, prob_dom, prob_nul]."""
    df["date"] = pd.to_datetime(df["date"])
    
    home_data = df[(df["home_team"] == home_team) | (df["away_team"] == home_team)].sort_values(by="date").tail(1)
    away_data = df[(df["home_team"] == away_team) | (df["away_team"] == away_team)].sort_values(by="date").tail(1)
    
    if home_data.empty or away_data.empty:
        return None
        
    def get_latest_stats(row, team_name):
        if row["home_team"] == team_name:
            return row["home_elo"], row["home_form"], row["home_goals_avg"], row["home_conceded_avg"]
        return row["away_elo"], row["away_form"], row["away_goals_avg"], row["away_conceded_avg"]
        
    h_elo, h_form, h_g, h_c = get_latest_stats(home_data.iloc[0], home_team)
    a_elo, a_form, a_g, a_c = get_latest_stats(away_data.iloc[0], away_team)
    
    elo_diff = h_elo - a_elo
    if not neutral: elo_diff += 100
    
    match_data = {
        "elo_diff": [elo_diff],
        "form_diff": [h_form - a_form],
        "home_goals_avg": [h_g],
        "away_goals_avg": [a_g],
        "home_conceded_avg": [h_c],
        "away_conceded_avg": [a_c]
    }
    
    X_pred = pd.DataFrame(match_data)
    X_pred_scaled = scaler.transform(X_pred)
    
    return model.predict_proba(X_pred_scaled)[0]

def predict_match(model, scaler, df, home_team, away_team, neutral=True):
    """Affiche proprement les prédictions dans le terminal."""
    prob = predict_match_prob(model, scaler, df, home_team, away_team, neutral)
    if prob is None:
        print(f"Erreur historique pour {home_team} ou {away_team}.")
        return
    print(f"\n=== PRÉDICTION STANDARDISÉE : {home_team} vs {away_team} ===")
    print(f"-> Victoire {home_team} : {prob[1]:.2%}")
    print(f"-> Match Nul : {prob[2]:.2%}")
    print(f"-> Victoire {away_team} : {prob[0]:.2%}")