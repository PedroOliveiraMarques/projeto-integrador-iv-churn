# Previsão de churn em telecomunicações — Projeto Integrador IV (P2)

IESB · Ciência de Dados e Inteligência Artificial

Dashboard interativo (Streamlit), notebook reprodutível e documentos da avaliação P2. A base é o *Telco Customer Churn* da IBM (7.043 clientes, 21 variáveis).

## Conteúdo

| Caminho | O que é |
|---|---|
| `app.py` | Dashboard Streamlit (5 abas: visão geral, exploração, modelos, simulador de risco, dados e qualidade) |
| `churn/data.py` | Carga, tratamento (imputação de `TotalCharges`), qualidade, IQR e dicionário de dados |
| `churn/modeling.py` | Pipeline, modelos, validação cruzada e métricas |
| `train.py` | Imprime no terminal as métricas exibidas no dashboard |
| `notebooks/churn_P2.ipynb` | Notebook executável com AED, tratamento, modelos e avaliação |
| `data/telco_customer_churn.csv` | Base de dados (IBM) |
| `figures/` | Figuras geradas pelo notebook e usadas no artigo |
| `docs/` | Artigo científico (.docx) e apresentação (.pptx) |

## Executar localmente

```bash
python -m venv .venv && source .venv/bin/activate   # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Os modelos são treinados na primeira execução (cerca de 15 segundos) e ficam em cache. Para conferir as métricas sem abrir o dashboard: `python train.py`.

Para o notebook: `pip install jupyter` e abra `notebooks/churn_P2.ipynb`. No Google Colab, clone o repositório e execute as células em ordem.

## Publicar no Streamlit Community Cloud

1. Acesse https://share.streamlit.io e entre com a conta do GitHub.
2. Clique em **Create app** e escolha este repositório, o branch `main` e o arquivo principal `app.py`.
3. Em **Advanced settings**, selecione Python 3.11 ou 3.12 e clique em **Deploy**.

## Metodologia em resumo

- Tratamento: 11 valores ausentes em `TotalCharges` (todos com `tenure = 0`) imputados com 0; sem duplicatas; sem outliers pelo critério do IQR.
- Partição: 80% treino e 20% teste, estratificada, semente 42.
- Modelos: regressão logística (referência), árvore de decisão, random forest e gradient boosting, com ponderação de classes nos três primeiros.
- Escolha do campeão: maior AUC média em validação cruzada de 5 partes no treino (sem usar o teste).

| Modelo | AUC (CV) | AUC (teste) | Precisão | Recall | F1 |
|---|---|---|---|---|---|
| Regressão logística | 0,846 | 0,842 | 0,504 | 0,783 | 0,614 |
| Árvore de decisão | 0,830 | 0,832 | 0,527 | 0,757 | 0,621 |
| Random forest | 0,845 | 0,842 | 0,536 | 0,773 | 0,633 |
| Gradient boosting | 0,849 | 0,845 | 0,676 | 0,535 | 0,597 |

Limiar 0,5. As diferenças de AUC entre os três melhores modelos são menores que o desvio-padrão da validação cruzada.

## Uso de inteligência artificial

Ferramentas de IA foram usadas como apoio ao desenvolvimento. A autoria, a verificação e a qualidade do trabalho são de responsabilidade do autor.
