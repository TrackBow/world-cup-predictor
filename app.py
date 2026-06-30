import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import monte_carlo_simulation

# Configuration de la page web
st.set_page_config(page_title="World Cup 2026 Predictor", page_icon="🏆", layout="centered")

PROCESSED_PATH = os.path.join("data", "processed", "cleaned_matches.csv")

@st.cache_resource
def load_model_and_data():
    if not os.path.exists(PROCESSED_PATH):
        return None, None, None, None
    df = pd.read_csv(PROCESSED_PATH)
    df["date"] = pd.to_datetime(df["date"])
    model, scaler = monte_carlo_simulation.train_prediction_model(df)
    all_teams = sorted(list(set(df["home_team"].unique()) | set(df["away_team"].unique())))
    stats_dict = monte_carlo_simulation.get_teams_stats_dict(df, all_teams)
    return model, scaler, stats_dict, all_teams, df

# Chargement des éléments
model, scaler, stats_dict, all_teams, df_matches = load_model_and_data()

def get_team_form_and_elo(df, team):
    """Extrait l'Elo actuel et la forme récente (5 derniers matchs) sous forme de badges textuels."""
    # Filtrer les matchs de l'équipe triés par date décroissante
    team_matches = df[(df["home_team"] == team) | (df["away_team"] == team)].sort_values(by="date", ascending=False).head(5)
    
    form_symbols = []
    for _, row in team_matches.iterrows():
        if row["home_team"] == team:
            if row["home_score"] > row["away_score"]:
                form_symbols.append("🟢") # Gagné
            elif row["home_score"] < row["away_score"]:
                form_symbols.append("🔴") # Perdu
            else:
                form_symbols.append("⚪") # Nul
        else:
            if row["away_score"] > row["home_score"]:
                form_symbols.append("🟢")
            elif row["away_score"] < row["home_score"]:
                form_symbols.append("🔴")
            else:
                form_symbols.append("⚪")
                
    # Inverser pour avoir l'ordre chronologique (du plus ancien au plus récent)
    form_symbols.reverse()
    form_str = " ".join(form_symbols) if form_symbols else "Aucun match récent"
    
    # Récupérer le dernier Elo disponible
    current_elo = int(stats_dict[team][0])
    return current_elo, form_str

def get_h2h_stats(df, team1, team2):
    """Calcule l'historique complet des confrontations directes entre deux équipes."""
    h2h = df[
        ((df["home_team"] == team1) & (df["away_team"] == team2)) |
        ((df["home_team"] == team2) & (df["away_team"] == team1))
    ]
    
    total = len(h2h)
    if total == 0:
        return None
        
    t1_wins = 0
    t2_wins = 0
    draws = 0
    
    for _, row in h2h.iterrows():
        if row["home_team"] == team1:
            if row["home_score"] > row["away_score"]: t1_wins += 1
            elif row["home_score"] < row["away_score"]: t2_wins += 1
            else: draws += 1
        else:
            if row["away_score"] > row["home_score"]: t1_wins += 1
            elif row["away_score"] < row["home_score"]: t2_wins += 1
            else: draws += 1
            
    return {"total": total, "t1_wins": t1_wins, "t2_wins": t2_wins, "draws": draws}

# Interface utilisateur
st.title("🏆 World Cup 2026 Match Predictor")
st.write("Sélectionnez deux nations pour estimer les probabilités du match basées sur l'Elo, la forme et l'historique.")

if model is None:
    st.error("Base de données introuvable. Veuillez lancer 'python main.py' d'abord.")
else:
    # Formulaire de sélection
    col1, col2 = st.columns(2)
    with col1:
        team_a = st.selectbox("Équipe A", all_teams, index=all_teams.index("France") if "France" in all_teams else 0)
        elo_a, form_a = get_team_form_and_elo(df_matches, team_a)
        st.markdown(f"**Elo Actuel :** `{elo_a} pts`")
        st.markdown(f"**Forme :** {form_a}")
        
    with col2:
        team_b = st.selectbox("Équipe B", all_teams, index=all_teams.index("Sweden") if "Sweden" in all_teams else 1)
        elo_b, form_b = get_team_form_and_elo(df_matches, team_b)
        st.markdown(f"**Elo Actuel :** `{elo_b} pts`")
        st.markdown(f"**Forme :** {form_b}")
        
    st.write("---")
    neutral = st.checkbox("Match sur Terrain Neutre (Mode Coupe du Monde)", value=True)

    if team_a == team_b:
        st.warning("Veuillez sélectionner deux équipes différentes.")
    else:
        # Affichage du Head-to-Head juste avant le bouton
        h2h_data = get_h2h_stats(df_matches, team_a, team_b)
        if h2h_data:
            st.info(f"📊 **Historique Direct ({h2h_data['total']} matchs) :** "
                    f"{team_a} ({h2h_data['t1_wins']} victoires) | "
                    f"Matchs Nuls ({h2h_data['draws']}) | "
                    f"{team_b} ({h2h_data['t2_wins']} victoires)")
        else:
            st.info("📊 **Historique Direct :** Aucune confrontation enregistrée dans la base de données entre ces deux pays.")

        # Bouton pour lancer la prédiction
        if st.button("Calculer les probabilités", type="primary"):
            t1_stats = stats_dict[team_a]
            t2_stats = stats_dict[team_b]
            
            elo_diff = t1_stats[0] - t2_stats[0]
            if not neutral:
                elo_diff += 100
                
            form_diff = t1_stats[1] - t2_stats[1]
            
            raw_features = np.array([[elo_diff, form_diff, t1_stats[2], t2_stats[2], t1_stats[3], t2_stats[3]]])
            features_scaled = scaler.transform(raw_features)
            prob = model.predict_proba(features_scaled)[0]
            
            p_loss = prob[0] * 100
            p_win  = prob[1] * 100
            p_draw = prob[2] * 100
            
            st.subheader("📊 Résultats des prédictions")
            
            m1, m2, m3 = st.columns(3)
            m1.metric(label=f"Victoire {team_a}", value=f"{p_win:.1f}%")
            m2.metric(label="Match Nul", value=f"{p_draw:.1f}%")
            m3.metric(label=f"Victoire {team_b}", value=f"{p_loss:.1f}%")
            
            fig, ax = plt.subplots(figsize=(8, 3))
            sns.set_theme(style="whitegrid")
            
            labels = [f"Victoire {team_a}", "Match Nul", f"Victoire {team_b}"]
            percentages = [p_win, p_draw, p_loss]
            colors = ["#2ecc71", "#95a5a6", "#e74c3c"]
            
            bars = sns.barplot(x=percentages, y=labels, palette=colors, hue=labels, legend=False, ax=ax)
            
            for p in ax.patches:
                width = p.get_width()
                if width > 1:
                    ax.text(width + 1, p.get_y() + p.get_height()/2, f"{width:.1f}%", va='center', ha='left', weight='bold')
                    
            ax.set_xlim(0, 105)
            plt.tight_layout()
            st.pyplot(fig)