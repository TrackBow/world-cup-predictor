import pandas as pd
import numpy as np

def get_match_importance(tournament):
    if tournament == "FIFA World Cup": return 60
    elif "Cup" in tournament or "Euro" in tournament or "Nations" in tournament: return 40
    elif tournament == "FIFA World Cup qualification": return 30
    return 20

def compute_elo_and_features(df):
    df = df.sort_values(by="date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    
    current_elo = {}
    # Historique pour chaque équipe : liste de tuples (date, elo_gagné_ou_perdu, buts_marqués, buts_encaissés)
    team_history = {}
    
    home_elos, away_elos = [], []
    home_form, away_form = [], []
    home_goals_avg, away_goals_avg = [], []
    home_conceded_avg, away_conceded_avg = [], []
    targets = []
    
    for idx, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]
        h_score = row["home_score"]
        a_score = row["away_score"]
        
        if home not in current_elo: current_elo[home] = 1500.0
        if away not in current_elo: current_elo[away] = 1500.0
        if home not in team_history: team_history[home] = []
        if away not in team_history: team_history[away] = []
        
        home_elos.append(current_elo[home])
        away_elos.append(current_elo[away])
        
        def get_recent_stats(history):
            if len(history) == 0:
                return 0.0, 1.0, 1.0 
            recent = history[-5:] 
            form = sum([h[0] for h in recent])
            avg_goals = np.mean([h[1] for h in recent])
            avg_conceded = np.mean([h[2] for h in recent])
            return form, avg_goals, avg_conceded

        h_f, h_g, h_c = get_recent_stats(team_history[home])
        a_f, a_g, a_c = get_recent_stats(team_history[away])
        
        home_form.append(h_f)
        away_form.append(a_f)
        home_goals_avg.append(h_g)
        away_goals_avg.append(a_g)
        home_conceded_avg.append(h_c)
        away_conceded_avg.append(a_c)
        
        if h_score > a_score: target = 1
        elif h_score < a_score: target = 0
        else: target = 2
        targets.append(target)
        
        dr = current_elo[home] - current_elo[away]
        if not row["neutral"]: dr += 100
        exp_home = 1 / (10 ** (-dr / 400) + 1)
        exp_away = 1 - exp_home
        
        w_home = 1.0 if target == 1 else (0.0 if target == 0 else 0.5)
        w_away = 1.0 - w_home
        
        k = get_match_importance(row["tournament"])
        goal_diff = abs(h_score - a_score)
        goal_factor = 1 if goal_diff <= 1 else (1.5 if goal_diff == 2 else 1.75 + (goal_diff - 3) / 8)
        
        old_home_elo = current_elo[home]
        old_away_elo = current_elo[away]
        
        current_elo[home] += k * goal_factor * (w_home - exp_home)
        current_elo[away] += k * goal_factor * (w_away - exp_away)
        
        team_history[home].append((current_elo[home] - old_home_elo, h_score, a_score))
        team_history[away].append((current_elo[away] - old_away_elo, a_score, h_score))
        
    df["home_elo"] = home_elos
    df["away_elo"] = away_elos
    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    df["home_form"] = home_form
    df["away_form"] = away_form
    df["form_diff"] = df["home_form"] - df["away_form"]
    df["home_goals_avg"] = home_goals_avg
    df["away_goals_avg"] = away_goals_avg
    df["home_conceded_avg"] = home_conceded_avg
    df["away_conceded_avg"] = away_conceded_avg
    df["result"] = targets
    
    return df