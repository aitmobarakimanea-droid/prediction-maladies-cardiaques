import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prédiction cardiaque", page_icon="❤️")


@st.cache_resource
def charger_modele():
    return joblib.load("results/modele_final.joblib")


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

if st.button("Prédire", type="primary"):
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