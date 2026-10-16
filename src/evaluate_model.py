"""
evaluate_model.py
-----------------
Script pour recalculer les métriques EXACTES du modèle Random Forest.
Résultat : Précision, Recall, F1-Score, Accuracy et Matrice de Confusion.
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ─── CHEMINS (relatifs à l'emplacement du script, peu importe d'où on le lance) ───
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "..", "artifacts")

DATASET_PATH = os.path.join(DATA_DIR, "dataset_model_normalized.csv")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "vulnerability_model.pkl")
QT_PATH = os.path.join(ARTIFACTS_DIR, "quantile_transformer.pkl")
FEATURE_NAMES_PATH = os.path.join(ARTIFACTS_DIR, "feature_names.pkl")

print("=" * 60)
print("  ÉVALUATION DU MODÈLE RANDOM FOREST — SNM")
print("=" * 60)

# ─── 1. CHARGEMENT DU DATASET ───────────────────────────────
print("\n[1/8] Chargement du dataset...")
df = pd.read_csv(DATASET_PATH, sep=";")
print(f"   Lignes totales : {len(df):,}")
print(f"   Colonnes       : {df.shape[1]}")

# ─── 2. CHARGEMENT DES ARTEFACTS ────────────────────────────
print("\n[2/8] Chargement du modele et des transformers...")
model = joblib.load(MODEL_PATH)
qt = joblib.load(QT_PATH)
print("   OK - Modele charge")

# Chargement optionnel des noms de features (si dispo), pour garantir
# le même ordre/sélection de colonnes qu'à l'entraînement
feature_names = None
if os.path.exists(FEATURE_NAMES_PATH):
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    print(f"   OK - {len(feature_names)} noms de features charges")
else:
    print("   ATTENTION - feature_names.pkl introuvable, "
          "l'ordre des colonnes du dataset sera utilisé tel quel")

# ─── 3. PRÉPARATION (identique à code_training.py) ──────────
df[["version_p", "version_full"]] = qt.transform(df[["version_p", "version_full"]])

X = df.drop(columns=["vulnerable"])
y = df["vulnerable"]

# Si on a les noms de features d'entraînement, on force le même ordre/sélection
if feature_names is not None:
    missing = set(feature_names) - set(X.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le dataset : {missing}")
    X = X[feature_names]

# Split IDENTIQUE à l'entraînement (même random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n[3/8] Split des donnees :")
print(f"   Train : {len(X_train):,} lignes")
print(f"   Test  : {len(X_test):,} lignes")

# ─── 4. PRÉDICTION SUR LE JEU DE TEST ──────────────────────
print("\n[4/8] Prediction sur le jeu de test...")
y_pred = model.predict(X_test)

# ─── 5. CALCUL DES MÉTRIQUES ───────────────────────────────
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

print("\n" + "=" * 60)
print("  RESULTATS OFFICIELS")
print("=" * 60)
print(f"\n   Accuracy  (Exactitude)  : {accuracy*100:.2f}%")
print(f"   Precision (Precision)   : {precision*100:.2f}%")
print(f"   Recall    (Rappel)      : {recall*100:.2f}%")
print(f"   F1-Score                : {f1:.4f}")

# ─── 6. MATRICE DE CONFUSION ───────────────────────────────
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"\n   Matrice de Confusion :")
print(f"      Vrais Positifs  (VP) : {tp:,}  ({tp/(tp+fn)*100:.1f}%)")
print(f"      Faux Négatifs   (FN) : {fn:,}  ({fn/(tp+fn)*100:.1f}%)")
print(f"      Vrais Négatifs  (VN) : {tn:,}  ({tn/(tn+fp)*100:.1f}%)")
print(f"      Faux Positifs   (FP) : {fp:,}  ({fp/(tn+fp)*100:.1f}%)")

# ─── 7. RAPPORT COMPLET ────────────────────────────────────
print(f"\n{'='*60}")
print("  RAPPORT DE CLASSIFICATION COMPLET")
print("=" * 60)
print(classification_report(y_test, y_pred,
      target_names=["Non vulnérable", "Vulnérable"]))

# ─── 8. INFO MODÈLE ────────────────────────────────────────
print(f"\n{'='*60}")
print("  HYPERPARAMETRES DU MODELE")
print("=" * 60)
print(f"   n_estimators     : {model.n_estimators}")
print(f"   max_depth        : {model.max_depth}")
print(f"   min_samples_split: {model.min_samples_split}")
print(f"   min_samples_leaf : {model.min_samples_leaf}")
print(f"   max_features     : {model.max_features}")
print(f"   class_weight     : {model.class_weight}")
print(f"   random_state     : {model.random_state}")
print(f"   Nombre de features : {model.n_features_in_}")