import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prédiction cardiaque", page_icon="❤️")


@st.cache_resource
def charger_modele():
    return joblib.load("results/modele_final.joblib")


st.markdown("""
<style>
.stApp {background: linear-gradient(160deg, #fff5f6 0%, #eef4ff 100%); color: #1f2937;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {color: #1f2937;}
.hero {text-align: center; padding: 2.5rem 1rem 1.5rem;}
.hero .coeur {font-size: 5rem; display: inline-block; animation: battre 1.2s infinite;}
.hero h1 {font-size: 2.6rem; color: #c81e4a;}
@keyframes battre {0%,100% {transform: scale(1);} 30% {transform: scale(1.15);}}
.stButton button {background: #c81e4a; border: none; border-radius: 30px;
                  padding: 0.6rem 1.5rem;}
.stButton button p {color: white; font-weight: 600;}
.stButton button:hover {background: #9f1239;}
</style>
""", unsafe_allow_html=True)

if "commence" not in st.session_state:
    st.session_state.commence = False

# Page d'accueil
if not st.session_state.commence:
    st.markdown("""
    <div class="hero">
      <div class="coeur">❤️</div>
      <h1>Welcome</h1>
      <h3>Prédiction des maladies cardiaques</h3>
      <p>Estimez le risque à partir de quelques données cliniques
         grâce au Machine Learning.</p>
    </div>
    """, unsafe_allow_html=True)
    _, centre, _ = st.columns([1, 1, 1])
    if centre.button("commencer  ➜", use_container_width=True):
        st.session_state.commence = True
        st.rerun()
    st.stop()

# Page de prédiction
if st.button("← Accueil"):
    st.session_state.commence = False
    st.rerun()

st.title("❤️ Prédiction des maladies cardiaques")
st.write("Remplissez les informations du patient puis cliquez sur **Prédire**.")

try:
    modele = charger_modele()
except FileNotFoundError:
    st.error("Modèle introuvable : lancez d'abord `python projet_cardio.py`.")
    st.stop()

niveaux = {1: "Normal", 2: "Au-dessus de la normale", 3: "Très élevé"}
oui_non = {0: "Non", 1: "Oui"}

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Âge (années)", 18, 100, 50)
    gender = st.selectbox("Sexe", [1, 2],
                          format_func={1: "Femme", 2: "Homme"}.get)
    taille = st.number_input("Taille (cm)", 120, 220, 168)
    poids = st.number_input("Poids (kg)", 35, 200, 72)
    ap_hi = st.number_input("Tension systolique", 80, 250, 120)
    ap_lo = st.number_input("Tension diastolique", 40, 200, 80)
with col2:
    cholesterol = st.selectbox("Cholestérol", [1, 2, 3], format_func=niveaux.get)
    gluc = st.selectbox("Glucose", [1, 2, 3], format_func=niveaux.get)
    smoke = st.selectbox("Fumeur", [0, 1], format_func=oui_non.get)
    alco = st.selectbox("Consomme de l'alcool", [0, 1], format_func=oui_non.get)
    active = st.selectbox("Activité physique", [0, 1], index=1,
                          format_func=oui_non.get)

bmi = poids / (taille / 100) ** 2
st.metric("IMC (BMI)", f"{bmi:.1f}")

if st.button("Prédire", type="primary", use_container_width=True):
    if ap_hi <= ap_lo:
        st.warning("La tension systolique doit être supérieure à la diastolique.")
    else:
        patient = pd.DataFrame([{
            "age_in_years": age, "bmi": bmi, "ap_hi": ap_hi, "ap_lo": ap_lo,
            "gender": gender, "cholesterol": cholesterol, "gluc": gluc,
            "smoke": smoke, "alco": alco, "active": active
        }])
        proba = float(modele.predict_proba(patient)[0, 1])

        st.subheader("Résultat")
        if proba >= 0.5:
            st.error("Risque de maladie cardiaque détecté")
        else:
            st.success("Pas de maladie cardiaque détectée par le modèle")
        st.write(f"Probabilité estimée : **{proba:.0%}**")
        st.progress(proba)

st.caption("Prototype académique : il ne remplace pas un avis médical.")