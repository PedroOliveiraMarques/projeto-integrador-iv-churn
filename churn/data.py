"""Carga e tratamento da base Telco Customer Churn (mesmo tratamento descrito no relatório da P1)."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "telco_customer_churn.csv"

SERVICOS_INTERNET = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

# Dicionário de dados (Tabela 4 do relatório parcial)
DICIONARIO = pd.DataFrame(
    [
        ("customerID", "Texto", "Código alfanumérico único", "Identificador único do cliente"),
        ("gender", "Categórica", "Female; Male", "Gênero do cliente"),
        ("SeniorCitizen", "Binária", "0; 1", "Indica se o cliente é idoso (1) ou não (0)"),
        ("Partner", "Binária", "Yes; No", "Indica se o cliente possui cônjuge/parceiro(a)"),
        ("Dependents", "Binária", "Yes; No", "Indica se o cliente possui dependentes"),
        ("tenure", "Numérica", "0 a 72", "Tempo de permanência do cliente, em meses"),
        ("PhoneService", "Binária", "Yes; No", "Indica se o cliente possui serviço telefônico"),
        ("MultipleLines", "Categórica", "Yes; No; No phone service", "Indica se o cliente possui múltiplas linhas"),
        ("InternetService", "Categórica", "DSL; Fiber optic; No", "Tipo de serviço de internet contratado"),
        ("OnlineSecurity", "Categórica", "Yes; No; No internet service", "Serviço adicional de segurança online"),
        ("OnlineBackup", "Categórica", "Yes; No; No internet service", "Serviço adicional de backup online"),
        ("DeviceProtection", "Categórica", "Yes; No; No internet service", "Serviço adicional de proteção de dispositivo"),
        ("TechSupport", "Categórica", "Yes; No; No internet service", "Serviço adicional de suporte técnico"),
        ("StreamingTV", "Categórica", "Yes; No; No internet service", "Serviço adicional de TV via streaming"),
        ("StreamingMovies", "Categórica", "Yes; No; No internet service", "Serviço adicional de filmes via streaming"),
        ("Contract", "Categórica", "Month-to-month; One year; Two year", "Tipo de contrato firmado com a operadora"),
        ("PaperlessBilling", "Binária", "Yes; No", "Indica se o cliente utiliza fatura digital"),
        ("PaymentMethod", "Categórica", "Electronic check; Mailed check; Bank transfer (automatic); Credit card (automatic)", "Forma de pagamento"),
        ("MonthlyCharges", "Numérica", "18,25 a 118,75", "Valor cobrado mensalmente, em US$"),
        ("TotalCharges", "Numérica", "0,00 a 8.684,80", "Valor total acumulado cobrado, em US$ (11 ausentes imputados como 0, tenure = 0)"),
        ("Churn", "Binária (alvo)", "Yes; No", "Variável-alvo: indica se o cliente cancelou o serviço"),
    ],
    columns=["Variável", "Tipo", "Valores possíveis", "Descrição"],
)


def carregar_bruto() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def carregar_tratado() -> pd.DataFrame:
    """Aplica o tratamento da P1.

    - TotalCharges vem como texto (11 espaços em branco); converte para número.
    - Os 11 ausentes são todos clientes com tenure == 0 (ausência estrutural) -> imputados com 0.
    - Cria a coluna binária ``ChurnBin`` (1 = cancelou).
    """
    df = carregar_bruto()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    ausentes = df["TotalCharges"].isna()
    # segurança: só imputa 0 se a ausência for estrutural (tenure == 0)
    assert (df.loc[ausentes, "tenure"] == 0).all(), "Ausências fora do padrão tenure == 0"
    df.loc[ausentes, "TotalCharges"] = 0.0
    df["ChurnBin"] = (df["Churn"] == "Yes").astype(int)
    df["SeniorCitizenTxt"] = np.where(df["SeniorCitizen"] == 1, "Sim", "Não")
    return df


def relatorio_qualidade(df_bruto: pd.DataFrame) -> dict:
    tc = pd.to_numeric(df_bruto["TotalCharges"].astype(str).str.strip(), errors="coerce")
    return {
        "registros": len(df_bruto),
        "variaveis": df_bruto.shape[1],
        "ids_duplicados": int(df_bruto["customerID"].duplicated().sum()),
        "linhas_duplicadas": int(df_bruto.duplicated().sum()),
        "totalcharges_ausentes": int(tc.isna().sum()),
        "ausentes_com_tenure_zero": int((df_bruto.loc[tc.isna(), "tenure"] == 0).sum()),
    }


def outliers_iqr(serie: pd.Series) -> dict:
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    iqr = q3 - q1
    inf, sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {"Q1": q1, "Q3": q3, "IQR": iqr, "Lim. inferior": inf, "Lim. superior": sup,
            "Nº de outliers": int(((serie < inf) | (serie > sup)).sum())}
