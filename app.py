import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import monte_carlo_simulation

st.set_page_config(page_title="World Cup 2026 Predictor", page_icon="🏆", layout="centered")

PROCESSED_PATH = os.path.join("data", "processed", "cleaned_matches.csv")

@st.cache_resource
def load_model_and_data():
    """Entraîne le modèle et charge les stats une seule fois grâce au cache Streamlit."""
    if not os.path.exists(PROCESSED_PATH):
        return None, None, None, None
    df = pd.read_csv(PROCESSED_PATH)
    df["date"] = pd.to_datetime(df["date"])
    model, scaler = monte_carlo_simulation.train_prediction_model(df)
    
    all_teams = sorted(list(set(df["home_team"].unique()) | set(df["away_team"].unique())))
    stats_dict = monte_carlo_simulation.get_teams_stats_dict(df, all_teams)
    
    return model, scaler, stats_dict, all_teams

model, scaler, stats_dict, all_teams = load_model_and_data()

st.title("🏆 World Cup 2026 Match Predictor")
st.write("Sélectionnez deux nations pour estimer les probabilités du match basées sur l'Elo et la forme récente.")

if model is None:
    st.error("Base de données introuvable. Veuillez lancer 'python main.py' d'abord.")
else:
    col1, col2 = st.columns(2)
    with col1:
        team_a = st.selectbox("Équipe à Domicile (ou Équipe 1)", all_teams, index=all_teams.index("France") if "France" in all_teams else 0)
    with col2:
        team_b = st.selectbox("Équipe à l'Extérieur (ou Équipe 2)", all_teams, index=all_teams.index("Brazil") if "Brazil" in all_teams else 1)
        
    neutral = st.checkbox("Match sur Terrain Neutre (Mode Coupe du Monde)", value=True)

    if team_a == team_b:
        st.warning("Veuillez sélectionner deux équipes différentes.")
    else:
        if st.button("Calculer les probabilités", type="primary"):
            
            t1_stats = stats_dict[team_a]
            t2_stats = stats_dict[team_b]
            
            elo_diff = t1_stats[0] - t2_stats[0]
            if not neutral:
                elo_diff += 100 
                
            form_diff = t1_stats[1] - t2_stats[1]
            
            import numpy as np
            raw_features = np.array([[elo_diff, form_diff, t1_stats[2], t2_stats[2], t1_stats[3], t2_stats[3]]])
            features_scaled = scaler.transform(raw_features)
            prob = model.predict_proba(features_scaled)[0]
            

            p_loss = prob[0] * 100  # Défaite Domicile = Victoire Extérieur
            p_win  = prob[1] * 100  # Victoire Domicile
            p_draw = prob[2] * 100  # Match Nul
            
            # --- AFFICHAGE DES RÉSULTATS ---
            st.subheader("📊 Résultats des prédictions")
            
            m1, m2, m3 = st.columns(3)
            m1.metric(label=f"Victoire {team_a}", value=f"{p_win:.1f}%")
            m2.metric(label="Match Nul", value=f"{p_draw:.1f}%")
            m3.metric(label=f"Victoire {team_b}", value=f"{p_loss:.1f}%")
            
            # --- CRÉATION DU GRAPHIQUE ---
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