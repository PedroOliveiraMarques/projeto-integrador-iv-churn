"""Treinamento e avaliação dos modelos de churn (plano da P1: Árvore, Random Forest, Gradient Boosting)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERICAS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERICAS + CATEGORICAS


def _preprocessador() -> ColumnTransformer:
    # "No internet service" / "No phone service" são categorias válidas (não são ausentes)
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERICAS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
    ])


def _modelos() -> dict:
    # class_weight="balanced" trata o desbalanceamento (73,5% x 26,5%) sem alterar os dados
    return {
        "Regressão Logística (baseline)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "Árvore de Decisão": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                                n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                                        subsample=0.8, random_state=SEED),
    }


@dataclass
class Resultado:
    pipelines: dict
    metricas: pd.DataFrame
    curvas_roc: dict
    matrizes: dict
    probas_teste: dict
    y_teste: np.ndarray
    X_teste: pd.DataFrame
    importancias: dict
    campeao: str


def treinar(df: pd.DataFrame, test_size: float = 0.2) -> Resultado:
    X, y = df[FEATURES], df["ChurnBin"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    pipelines, linhas, rocs, mats, probas, imps = {}, [], {}, {}, {}, {}
    for nome, modelo in _modelos().items():
        pipe = Pipeline([("prep", _preprocessador()), ("modelo", modelo)])
        auc_cv = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        pred = (p >= 0.5).astype(int)
        linhas.append({
            "Modelo": nome,
            "Acurácia": accuracy_score(y_te, pred),
            "Precisão": precision_score(y_te, pred),
            "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred),
            "AUC (teste)": roc_auc_score(y_te, p),
            "AUC (CV 5-fold, treino)": auc_cv.mean(),
            "Desvio AUC (CV)": auc_cv.std(),
        })
        fpr, tpr, _ = roc_curve(y_te, p)
        rocs[nome] = (fpr, tpr)
        mats[nome] = confusion_matrix(y_te, pred)
        probas[nome] = p
        pipelines[nome] = pipe

        nomes = pipe.named_steps["prep"].get_feature_names_out()
        m = pipe.named_steps["modelo"]
        if hasattr(m, "feature_importances_"):
            imps[nome] = pd.Series(m.feature_importances_, index=nomes)
        elif hasattr(m, "coef_"):
            imps[nome] = pd.Series(np.abs(m.coef_[0]), index=nomes)

    metricas = pd.DataFrame(linhas).set_index("Modelo")
    campeao = metricas["AUC (CV 5-fold, treino)"].idxmax()  # escolha sem olhar o teste
    return Resultado(pipelines, metricas, rocs, mats, probas, y_te.values, X_te, imps, campeao)


def metricas_no_limiar(y_true, proba, limiar: float) -> dict:
    pred = (proba >= limiar).astype(int)
    return {
        "Acurácia": accuracy_score(y_true, pred),
        "Precisão": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "matriz": confusion_matrix(y_true, pred),
    }


def limpar_nome_feature(nome: str) -> str:
    return nome.replace("num__", "").replace("cat__", "").replace("_", " = ", 1)
