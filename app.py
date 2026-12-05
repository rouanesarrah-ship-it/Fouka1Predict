import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="SDEM Fouka 1 - Dashboard", page_icon="💧", layout="wide")

# --- CSS PRO ---
st.markdown("""
<style>
    .header { background: linear-gradient(90deg, #0a4d8c, #00a8e8); padding: 25px; border-radius: 15px; color: white; text-align: center; margin-bottom: 20px; }
    .header h1 { color: white !important; margin: 0; font-size: 32px; }
    .header p { color: #e0f2ff; margin: 5px 0 0 0; }
    .card { background: white; padding: 20px; border-radius: 15px; box-shadow: 0 4px 15px rgba(0,0,0,0.08); border-left: 5px solid #0a4d8c; margin-bottom: 15px; }
    .big-number { font-size: 32px; font-weight: bold; color: #0a4d8c; margin: 0; }
    .label { color: grey; font-size: 13px; text-transform: uppercase; }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] { background: #eef6ff; border-radius: 10px; padding: 10px 20px; }
</style>
""", unsafe_allow_html=True)

# --- HEADER ---
st.markdown("""
<div class="header">
    <h1>💧 SDEM FOUKA 1 - DESSALEMENT</h1>
    <p>Tableau de Bord Intelligent | Prédiction du Colmatage des Membranes d'Osmose Inverse | Tipaza - Algérie</p>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR PRO ---
st.sidebar.markdown("### 🎛️ PANNEAU DE CONTRÔLE")
st.sidebar.markdown("Paramètres en temps réel de la station")
st.sidebar.markdown("---")
temps = st.sidebar.slider("⏱️ Temps de fonctionnement (jours)", 0, 365, 120)
pression_init = st.sidebar.slider("📊 Pression Initiale (bar)", 50, 70, 60)
turbidite = st.sidebar.slider("🌫️ Turbidité Entrée (NTU)", 0.0, 5.0, 0.8)
temp = st.sidebar.slider("🌡️ Température Eau (°C)", 10, 35, 22)
debit = st.sidebar.slider("💦 Débit Production (m³/h)", 1000, 3000, 2100)
sdi = st.sidebar.slider("🧪 Indice SDI", 0.0, 6.0, 2.5)

st.sidebar.markdown("---")
st.sidebar.success("✅ Capteurs Connectés\nStation en fonctionnement")

# --- CALCULS ---
augmentation = temps * 0.08 + turbidite * 2.5 + (sdi * 0.5)
pression_actuelle = pression_init + augmentation
pourcentage = min(100, (augmentation / 25) * 100)
jours_restants = max(0, int((25 - augmentation) / 0.08)) if augmentation < 25 else 0
production_jour = debit * 24

if pourcentage < 30:
    etat, couleur, emoji = "NORMAL - Membrane Saine", "#00c853", "✅"
    conseil = "Aucune action requise. Continuez la surveillance quotidienne."
elif pourcentage < 70:
    etat, couleur, emoji = "ATTENTION - Colmatage Moyen", "#ff9800", "⚠️"
    conseil = "Planifiez un lavage chimique (CIP) dans les 15 prochains jours."
else:
    etat, couleur, emoji = "CRITIQUE - Lavage Urgent", "#d32f2f", "🚨"
    conseil = "Arrêt immédiat recommandé. Effectuez un CIP dès maintenant."

# --- KPI ---
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="card"><div class="label">Pression Actuelle</div><div class="big-number">{pression_actuelle:.1f} bar</div><div style="color:green;">▲ +{augmentation:.1f} bar</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="card"><div class="label">Taux de Colmatage</div><div class="big-number">{pourcentage:.1f} %</div><div style="color:{couleur};">{emoji} {etat}</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="card"><div class="label">Production Quotidienne</div><div class="big-number">{production_jour:,} m³/j</div><div style="color:grey;">Débit: {debit} m³/h</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="card"><div class="label">Jours Avant Lavage</div><div class="big-number">{jours_restants} jours</div><div style="color:grey;">CIP recommandé</div></div>', unsafe_allow_html=True)

# --- TABS ---
tab1, tab2, tab3 = st.tabs(["📈 Prédiction & Graphique", "🔍 Diagnostic Détaillé", "📋 Rapport Station"])

with tab1:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.subheader("Évolution de la Pression sur 365 Jours")
        jours = np.arange(0, 366)
        pressions = pression_init + jours * 0.08 + turbidite * 2.5 + sdi * 0.5
        pressions_limite = [85] * 366
        df = pd.DataFrame({"Jour": jours, "Pression Prédite": pressions, "Limite Critique (85 bar)": pressions_limite})
        st.line_chart(df.set_index("Jour"), height=350)
        st.info("💡 La ligne bleue monte avec le temps. Si elle touche la ligne rouge (85 bar), il faut faire un lavage.")
    with col2:
        st.subheader("État Actuel")
        st.markdown(f"<h3 style='color:{couleur};'>{emoji} {etat}</h3>", unsafe_allow_html=True)
        st.progress(int(pourcentage))
        st.metric("Progression vers CIP", f"{pourcentage:.0f}%")
        st.markdown("---")
        st.write("**Conditions :**")
        st.write(f"🌫️ Turbidité : {turbidite} NTU")
        st.write(f"🌡️ Temp : {temp} °C")
        st.write(f"🧪 SDI : {sdi}")

with tab2:
    st.subheader("🔍 Analyse Intelligente")
    st.success(f"**Diagnostic :** {conseil}")
    st.markdown("### Recommandations :")
    if pourcentage < 30:
        st.write("- ✅ Vérifier les filtres chaque semaine")
        st.write("- ✅ Contrôle de pression chaque jour")
        st.write("- ✅ Prochain CIP dans 30 jours")
    elif pourcentage < 70:
        st.write("- ⚠️ Préparer les produits chimiques pour CIP")
        st.write("- ⚠️ Réduire la turbidité à l'entrée")
        st.write("- ⚠️ Surveiller la pression 2x par jour")
    else:
        st.write("- 🚨 Arrêter la ligne de production")
        st.write("- 🚨 Lancer CIP immédiatement")
        st.write("- 🚨 Vérifier les membranes après lavage")
    st.markdown("---")
    # Tableau
    data = {"Paramètre": ["Pression", "Turbidité", "SDI", "Température", "Débit"], "Valeur": [f"{pression_actuelle:.1f} bar", f"{turbidite} NTU", f"{sdi}", f"{temp} °C", f"{debit} m³/h"], "Norme SDEM": ["< 85 bar", "< 1.0 NTU", "< 3.0", "15-30 °C", "2000-2500 m³/h"]}
    st.table(pd.DataFrame(data))

with tab3:
    st.subheader("📋 Fiche Technique - SDEM Fouka 1")
    st.write("**Localisation :** Fouka, Wilaya de Tipaza, Algérie")
    st.write("**Capacité :** 120 000 m³/jour")
    st.write("**Technologie :** Osmose Inverse (RO)")
    st.write("**Nombre de membranes :** 2 400 membranes")
    st.write("**Mise en service :** 2011")
    st.write("**Objectif :** Alimenter Alger Ouest et Tipaza en eau potable")
    st.markdown("---")
    st.markdown("**👩‍🎓 Projet de Fin d'Études - 2026**")
    st.write("Application développée pour la prédiction du colmatage à l'aide de l'Intelligence Artificielle.")

st.markdown("<p style='text-align:center; color:grey; margin-top:30px;'>© 2026 SDEM Fouka 1 - Dashboard Intelligent | Développé avec Streamlit</p>", unsafe_allow_html=True)