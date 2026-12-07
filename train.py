"""Treina os modelos e imprime as métricas (reproduz os números exibidos no dashboard).

Uso:  python train.py
"""
from churn.data import carregar_tratado
from churn.modeling import treinar

if __name__ == "__main__":
    res = treinar(carregar_tratado())
    print(res.metricas.round(4).to_string())
    print("\nModelo campeão (maior AUC em validação cruzada):", res.campeao)
