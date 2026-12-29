# ============================================================
# PROJET : PREDICTION DES MALADIES CARDIAQUES
# Modèles : Régression Logistique, Random Forest, XGBoost
# Dataset : cardio_train.csv
# ============================================================

# ============================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ============================================================
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     RandomizedSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)


def sauvegarder(nom_fichier):
    """Enregistre le graphique courant dans results/ puis le ferme."""
    plt.tight_layout()
    plt.savefig("results/" + nom_fichier)
    plt.close()


# ============================================================
# 2. CHARGEMENT DU DATASET
# ============================================================
# sep=None : détecte automatiquement le séparateur (, ou ;)
df = pd.read_csv("cardio_train.csv", sep=None, engine="python")

# Créer les colonnes si elles n'existent pas (version originale du dataset)
if "age_in_years" not in df.columns:
    df["age_in_years"] = df["age"] / 365.25
if "bmi" not in df.columns:
    df["bmi"] = df["weight"] / (df["height"] / 100) ** 2

print("\n===== APERCU =====")
print(df.head())
print("Dimensions :", df.shape)
df.info()
print(df.describe())
print("\nValeurs manquantes :")
print(df.isnull().sum())
print("\nRépartition de la cible (%) :")
print(df["cardio"].value_counts(normalize=True) * 100)

# ============================================================
# 3. NETTOYAGE DES DONNEES
# ============================================================
variables_numeriques = ["age_in_years", "bmi", "ap_hi", "ap_lo"]
variables_categorielles = ["gender", "cholesterol", "gluc",
                           "smoke", "alco", "active"]
variables = variables_numeriques + variables_categorielles

# On garde seulement les variables utiles (sans id) et la cible
df_clean = df[variables + ["cardio"]].dropna(subset=["cardio"]).copy()
df_clean["age_in_years"] = df_clean["age_in_years"].round()

nombre_avant = len(df_clean)
df_clean = df_clean.drop_duplicates()

# Seuils de nettoyage choisis pour le projet (pas des critères médicaux)
df_clean = df_clean[
    df_clean["ap_hi"].between(80, 250)
    & df_clean["ap_lo"].between(40, 200)
    & (df_clean["ap_hi"] > df_clean["ap_lo"])
    & df_clean["bmi"].between(10, 80)
]

print("\n===== NETTOYAGE =====")
print("Lignes avant :", nombre_avant)
print("Lignes après :", len(df_clean))
df_clean.to_csv("results/dataset_cleaned.csv", index=False)

# ============================================================
# 4. ANALYSE EXPLORATOIRE
# ============================================================
plt.figure(figsize=(7, 5))
sns.countplot(data=df_clean, x="cardio")
plt.title("Répartition des maladies cardiaques (0 = sain, 1 = malade)")
sauvegarder("01_distribution_cardio.png")

plt.figure(figsize=(8, 5))
sns.histplot(data=df_clean, x="age_in_years", bins=30)
plt.title("Distribution de l'âge")
sauvegarder("02_distribution_age.png")

plt.figure(figsize=(7, 5))
sns.countplot(data=df_clean, x="gender", hue="cardio")
plt.title("Maladies cardiaques selon le sexe")
sauvegarder("03_maladie_sexe.png")

plt.figure(figsize=(11, 8))
sns.heatmap(df_clean.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Matrice de corrélation")
sauvegarder("04_correlation.png")

# ============================================================
# 5. SEPARATION TRAIN / TEST
# ============================================================
X = df_clean[variables]
y = df_clean["cardio"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print("\nTrain :", X_train.shape, "| Test :", X_test.shape)

# ============================================================
# 6. PRETRAITEMENT (appris sur le train seulement : pas de fuite)
# ============================================================
preprocessing = ColumnTransformer([
    ("num", Pipeline([
        ("imputation", SimpleImputer(strategy="median")),
        ("normalisation", StandardScaler())
    ]), variables_numeriques),
    ("cat", Pipeline([
        ("imputation", SimpleImputer(strategy="most_frequent")),
        ("encodage", OneHotEncoder(handle_unknown="ignore"))
    ]), variables_categorielles)
])

# ============================================================
# 7. MODELES ET HYPERPARAMETRES
# ============================================================
modeles = {
    "Régression Logistique": (
        LogisticRegression(max_iter=2000, random_state=42),
        {"model__C": [0.01, 0.1, 1, 10, 100],
         "model__class_weight": ["balanced", None]}
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {"model__n_estimators": [200, 300],
         "model__max_depth": [8, 10, 15],
         "model__min_samples_leaf": [2, 5, 10],
         "model__max_features": ["sqrt", "log2"],
         "model__class_weight": ["balanced", None]}
    ),
    "XGBoost": (
        XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
        {"model__n_estimators": [150, 250, 350],
         "model__max_depth": [3, 4, 5],
         "model__learning_rate": [0.03, 0.05, 0.1],
         "model__subsample": [0.8, 1.0],
         "model__colsample_bytree": [0.8, 1.0],
         "model__reg_lambda": [1, 3, 5]}
    )
}

# ============================================================
# 8. VALIDATION CROISEE ET OPTIMISATION (train seulement)
# ============================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
meilleurs_modeles = {}
scores_cv = {}

for nom, (modele, parametres) in modeles.items():
    print("\n===== OPTIMISATION :", nom, "=====")
    recherche = RandomizedSearchCV(
        Pipeline([("preprocessing", preprocessing), ("model", modele)]),
        param_distributions=parametres,
        n_iter=8,
        scoring="f1",  # équilibre entre précision et rappel
        cv=cv,
        random_state=42,
        n_jobs=-1
    )
    recherche.fit(X_train, y_train)

    meilleurs_modeles[nom] = recherche.best_estimator_
    scores_cv[nom] = recherche.best_score_
    print("Paramètres :", recherche.best_params_)
    print("F1 moyen (CV) :", round(recherche.best_score_, 4))

# Le modèle final est choisi AVANT de regarder le jeu de test
meilleur_nom = max(scores_cv, key=scores_cv.get)
print("\nModèle retenu (validation croisée) :", meilleur_nom)

# ============================================================
# 9. EVALUATION FINALE SUR LE TEST
# ============================================================
resultats = []
probabilites = {}

for nom, modele in meilleurs_modeles.items():
    y_pred = modele.predict(X_test)
    y_proba = modele.predict_proba(X_test)[:, 1]
    probabilites[nom] = y_proba

    cm = confusion_matrix(y_test, y_pred)
    resultats.append({
        "Modèle": nom,
        "F1 (CV)": scores_cv[nom],
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "AUC-ROC": roc_auc_score(y_test, y_proba),
        "Faux négatifs": cm[1, 0]
    })

    print("\n=====", nom, "=====")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Sain", "Malade"],
                yticklabels=["Sain", "Malade"])
    plt.title("Matrice de confusion - " + nom)
    plt.xlabel("Prédictions")
    plt.ylabel("Valeurs réelles")
    sauvegarder("matrice_" + nom.lower().replace(" ", "_") + ".png")

df_resultats = pd.DataFrame(resultats)
print("\n===== COMPARAISON DES MODELES =====")
print(df_resultats.round(4).to_string(index=False))
df_resultats.to_csv("results/comparaison_modeles.csv", index=False)

df_resultats.set_index("Modèle")[
    ["Accuracy", "Precision", "Recall", "F1-score", "AUC-ROC"]
].plot(kind="bar", figsize=(12, 6))
plt.title("Comparaison des performances")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
sauvegarder("05_comparaison_modeles.png")

# ============================================================
# 10. COURBES ROC
# ============================================================
plt.figure(figsize=(9, 6))
for nom, y_proba in probabilites.items():
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr,
             label=f"{nom} (AUC = {roc_auc_score(y_test, y_proba):.3f})")
plt.plot([0, 1], [0, 1], "--", label="Aléatoire")
plt.title("Courbes ROC")
plt.xlabel("Taux de faux positifs")
plt.ylabel("Taux de vrais positifs")
plt.legend()
sauvegarder("06_courbes_ROC.png")

# ============================================================
# 11. IMPORTANCE DES VARIABLES (modèle retenu)
# ============================================================
modele_final = meilleurs_modeles[meilleur_nom]
importance = permutation_importance(
    modele_final, X_test, y_test, scoring="f1",
    n_repeats=5, random_state=42)

serie = pd.Series(importance.importances_mean, index=variables).sort_values()
plt.figure(figsize=(9, 6))
serie.plot(kind="barh")
plt.title("Importance des variables - " + meilleur_nom)
sauvegarder("07_importance_variables.png")

# ============================================================
# 12. SAUVEGARDE DU MODELE FINAL
# ============================================================
joblib.dump(modele_final, "results/modele_final.joblib")
print("\nPROJET TERMINE : les résultats sont dans le dossier results.")
