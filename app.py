"""Dashboard interativo — Previsão de churn em telecomunicações (Projeto Integrador IV, P2)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from churn.data import DICIONARIO, carregar_bruto, carregar_tratado, outliers_iqr, relatorio_qualidade
from churn.modeling import FEATURES, limpar_nome_feature, metricas_no_limiar, treinar

st.set_page_config(page_title="Churn em Telecom", page_icon="📉", layout="wide")

COR_SIM, COR_NAO = "#C0392B", "#2E86AB"
TRAD = {
    "Contract": {"Month-to-month": "Mensal", "One year": "Anual", "Two year": "Bienal"},
    "InternetService": {"DSL": "DSL", "Fiber optic": "Fibra ótica", "No": "Sem internet"},
}
ROTULOS = {
    "Contract": "Tipo de contrato", "InternetService": "Tipo de internet", "PaymentMethod": "Forma de pagamento",
    "SeniorCitizenTxt": "Cliente idoso", "Partner": "Possui parceiro(a)", "Dependents": "Possui dependentes",
    "PaperlessBilling": "Fatura digital", "gender": "Gênero", "OnlineSecurity": "Segurança online",
    "TechSupport": "Suporte técnico", "OnlineBackup": "Backup online", "DeviceProtection": "Proteção de dispositivo",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming filmes", "MultipleLines": "Múltiplas linhas",
    "PhoneService": "Serviço telefônico",
}


@st.cache_data
def dados():
    return carregar_tratado()


@st.cache_resource(show_spinner="Treinando os modelos (apenas na primeira execução)...")
def modelos():
    return treinar(dados())


df = dados()
res = modelos()

# ------------------------------------------------------------------ Filtros
st.sidebar.header("Filtros da base")
contratos = st.sidebar.multiselect("Tipo de contrato", df["Contract"].unique(), default=list(df["Contract"].unique()),
                                   format_func=lambda x: TRAD["Contract"][x])
internet = st.sidebar.multiselect("Tipo de internet", df["InternetService"].unique(),
                                  default=list(df["InternetService"].unique()),
                                  format_func=lambda x: TRAD["InternetService"][x])
pagto = st.sidebar.multiselect("Forma de pagamento", df["PaymentMethod"].unique(),
                               default=list(df["PaymentMethod"].unique()))
idoso = st.sidebar.radio("Cliente idoso", ["Todos", "Sim", "Não"], horizontal=True)
ten = st.sidebar.slider("Tempo de permanência (meses)", 0, 72, (0, 72))
cob = st.sidebar.slider("Cobrança mensal (US$)", float(df.MonthlyCharges.min()), float(df.MonthlyCharges.max()),
                        (float(df.MonthlyCharges.min()), float(df.MonthlyCharges.max())))

f = df[df.Contract.isin(contratos) & df.InternetService.isin(internet) & df.PaymentMethod.isin(pagto)
       & df.tenure.between(*ten) & df.MonthlyCharges.between(*cob)]
if idoso != "Todos":
    f = f[f.SeniorCitizenTxt == idoso]

st.sidebar.caption(f"{len(f):,} de {len(df):,} clientes selecionados".replace(",", "."))
st.sidebar.caption("Os filtros valem para as abas Visão geral e Exploração.")

st.title("📉 Previsão de cancelamento de clientes (churn) em telecomunicações")
st.caption("Projeto Integrador IV · IESB · Base: Telco Customer Churn (IBM) — 7.043 clientes, 21 variáveis")

aba1, aba2, aba3, aba4, aba5 = st.tabs(
    ["📊 Visão geral", "🔎 Exploração", "🤖 Modelos", "🎯 Simulador de risco", "🗂️ Dados e qualidade"])

# ------------------------------------------------------------------ Visão geral
with aba1:
    if f.empty:
        st.warning("Nenhum cliente com os filtros atuais.")
    else:
        taxa = f.ChurnBin.mean()
        base_taxa = df.ChurnBin.mean()
        c = st.columns(5)
        c[0].metric("Clientes", f"{len(f):,}".replace(",", "."))
        c[1].metric("Taxa de churn", f"{taxa:.2%}".replace(".", ","), f"{(taxa - base_taxa) * 100:+.2f} p.p. vs. base".replace(".", ","),
                    delta_color="inverse")
        c[2].metric("Cobrança mensal média", f"US$ {f.MonthlyCharges.mean():.2f}".replace(".", ","))
        c[3].metric("Permanência média", f"{f.tenure.mean():.1f} meses".replace(".", ","))
        receita_risco = f.loc[f.ChurnBin == 1, "MonthlyCharges"].sum()
        c[4].metric("Receita mensal já perdida", f"US$ {receita_risco:,.0f}".replace(",", "."))

        a, b = st.columns(2)
        with a:
            g = f.groupby("Contract").ChurnBin.agg(["mean", "size"]).reset_index()
            g["Contrato"] = g.Contract.map(TRAD["Contract"])
            fig = px.bar(g, x="Contrato", y="mean", text=g["mean"].map(lambda v: f"{v:.1%}".replace(".", ",")),
                         title="Taxa de churn por tipo de contrato", labels={"mean": "Taxa de churn"},
                         category_orders={"Contrato": ["Mensal", "Anual", "Bienal"]}, color_discrete_sequence=[COR_SIM])
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
        with b:
            fig = px.histogram(f, x="tenure", color="Churn", nbins=36, barmode="overlay", opacity=0.7,
                               color_discrete_map={"Yes": COR_SIM, "No": COR_NAO},
                               title="Distribuição do tempo de permanência", labels={"tenure": "Meses"})
            st.plotly_chart(fig, width="stretch")

        a, b = st.columns(2)
        with a:
            g = f.groupby("InternetService").ChurnBin.agg(["mean", "size"]).reset_index()
            g["Internet"] = g.InternetService.map(TRAD["InternetService"])
            fig = px.bar(g, x="Internet", y="mean", text=g["mean"].map(lambda v: f"{v:.1%}".replace(".", ",")),
                         title="Taxa de churn por tipo de internet", labels={"mean": "Taxa de churn"},
                         color_discrete_sequence=[COR_SIM])
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
        with b:
            fig = px.box(f, x="Churn", y="MonthlyCharges", color="Churn", points=False,
                         color_discrete_map={"Yes": COR_SIM, "No": COR_NAO},
                         title="Cobrança mensal por status de churn", labels={"MonthlyCharges": "US$ / mês"})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ Exploração
with aba2:
    if f.empty:
        st.warning("Nenhum cliente com os filtros atuais.")
    else:
        st.subheader("Taxa de churn por variável")
        var = st.selectbox("Escolha a variável categórica", list(ROTULOS), format_func=lambda v: ROTULOS[v])
        g = f.groupby(var).ChurnBin.agg(taxa="mean", clientes="size").reset_index().sort_values("taxa", ascending=False)
        fig = px.bar(g, x=var, y="taxa", text=g.taxa.map(lambda v: f"{v:.1%}".replace(".", ",")),
                     hover_data={"clientes": True}, labels={"taxa": "Taxa de churn", var: ROTULOS[var]},
                     color_discrete_sequence=[COR_SIM])
        fig.update_yaxes(tickformat=".0%")
        fig.add_hline(y=df.ChurnBin.mean(), line_dash="dash", annotation_text="média da base")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Relação entre duas variáveis numéricas")
        a, b, c = st.columns(3)
        x = a.selectbox("Eixo X", ["tenure", "MonthlyCharges", "TotalCharges"], index=0)
        y = b.selectbox("Eixo Y", ["tenure", "MonthlyCharges", "TotalCharges"], index=1)
        amostra = c.slider("Amostra de pontos", 200, len(f), min(1500, len(f))) if len(f) > 200 else len(f)
        fig = px.scatter(f.sample(amostra, random_state=1), x=x, y=y, color="Churn", opacity=0.55,
                         color_discrete_map={"Yes": COR_SIM, "No": COR_NAO})
        st.plotly_chart(fig, width="stretch")

        st.subheader("Mapa de calor: contrato × internet")
        h = f.pivot_table(index=f.Contract.map(TRAD["Contract"]), columns=f.InternetService.map(TRAD["InternetService"]),
                          values="ChurnBin", aggfunc="mean")
        fig = px.imshow(h, text_auto=".1%", color_continuous_scale="Reds", aspect="auto",
                        labels=dict(color="Taxa de churn", x="Internet", y="Contrato"))
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ Modelos
with aba3:
    st.subheader("Desempenho dos modelos (partição de teste: 20%, estratificada, semente 42)")
    st.caption("O campeão é escolhido pela AUC média em validação cruzada de 5 folds no treino, sem consultar o teste. "
               "Limiar padrão de classificação: 0,5. O desbalanceamento é tratado com ponderação de classes.")
    m = res.metricas.copy()
    st.dataframe(m.style.format("{:.3f}").highlight_max(axis=0, color="#d8f0d8"), width="stretch")
    st.success(f"Modelo campeão: **{res.campeao}** (maior AUC em validação cruzada).")

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for nome, (fpr, tpr) in res.curvas_roc.items():
            fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{nome} (AUC={m.loc[nome, 'AUC (teste)']:.3f})")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Aleatório")
        fig.update_layout(title="Curvas ROC (teste)", xaxis_title="Taxa de falsos positivos",
                          yaxis_title="Taxa de verdadeiros positivos", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
    with b:
        modelo_sel = st.selectbox("Modelo para análise", list(res.pipelines), index=list(res.pipelines).index(res.campeao))
        imp = res.importancias[modelo_sel].rename(index=limpar_nome_feature).sort_values().tail(12)
        rot = "Importância (|coeficiente|)" if "Logística" in modelo_sel else "Importância (impureza)"
        fig = px.bar(imp, orientation="h", title=f"Variáveis mais importantes — {modelo_sel}", labels={"value": rot, "index": ""},
                     color_discrete_sequence=[COR_SIM])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Limiar de decisão e matriz de confusão")
    limiar = st.slider("Limiar de probabilidade para classificar como churn", 0.05, 0.95, 0.50, 0.01)
    mm = metricas_no_limiar(res.y_teste, res.probas_teste[modelo_sel], limiar)
    a, b = st.columns([1, 1])
    with a:
        cm = mm["matriz"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", x=["Previsto: Não", "Previsto: Sim"],
                        y=["Real: Não", "Real: Sim"], title=f"Matriz de confusão — {modelo_sel}")
        st.plotly_chart(fig, width="stretch")
    with b:
        k = st.columns(4)
        for col, nome in zip(k, ["Acurácia", "Precisão", "Recall", "F1"]):
            col.metric(nome, f"{mm[nome]:.3f}".replace(".", ","))
        st.markdown("**Análise de custo-benefício da campanha de retenção**")
        v = st.number_input("Valor retido por cliente salvo (US$)", 0, 5000, 500, 50)
        cst = st.number_input("Custo da ação por cliente abordado (US$)", 0, 1000, 50, 10)
        taxa_suc = st.slider("Taxa de sucesso da ação de retenção", 0.0, 1.0, 0.30, 0.05)
        tn, fp, fn, tp = cm.ravel()
        lucro = tp * taxa_suc * v - (tp + fp) * cst
        st.metric("Resultado líquido estimado (partição de teste)", f"US$ {lucro:,.0f}".replace(",", "."))
        st.caption("Estimativa ilustrativa: clientes abordados = previstos como churn. Os parâmetros são hipóteses do usuário.")
    ts = np.arange(0.05, 0.96, 0.01)
    lucros = []
    for t in ts:
        c_ = metricas_no_limiar(res.y_teste, res.probas_teste[modelo_sel], t)["matriz"].ravel()
        lucros.append(c_[3] * taxa_suc * v - (c_[3] + c_[1]) * cst)
    fig = px.line(x=ts, y=lucros, labels={"x": "Limiar", "y": "Resultado líquido (US$)"},
                  title="Resultado líquido estimado × limiar")
    fig.add_vline(x=limiar, line_dash="dash")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ Simulador
with aba4:
    st.subheader("Simulador de risco de cancelamento")
    st.caption("Informe o perfil de um cliente e veja a probabilidade de churn estimada pelo modelo escolhido.")
    esc = st.selectbox("Modelo", list(res.pipelines), index=list(res.pipelines).index(res.campeao), key="sim_modelo")
    pipe = res.pipelines[esc]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Perfil e contrato**")
        tenure = st.slider("Permanência (meses)", 0, 72, 6)
        contrato = st.selectbox("Contrato", ["Month-to-month", "One year", "Two year"], format_func=lambda x: TRAD["Contract"][x])
        pagamento = st.selectbox("Forma de pagamento", sorted(df.PaymentMethod.unique()))
        fatura = st.selectbox("Fatura digital", ["Yes", "No"])
        sen = st.selectbox("Cliente idoso", [0, 1], format_func=lambda x: "Sim" if x else "Não")
        parceiro = st.selectbox("Possui parceiro(a)", ["No", "Yes"])
        dep = st.selectbox("Possui dependentes", ["No", "Yes"])
        genero = st.selectbox("Gênero", ["Female", "Male"])
    with c2:
        st.markdown("**Serviços**")
        tel = st.selectbox("Serviço telefônico", ["Yes", "No"])
        linhas = st.selectbox("Múltiplas linhas", ["No", "Yes"] if tel == "Yes" else ["No phone service"])
        net = st.selectbox("Internet", ["Fiber optic", "DSL", "No"], format_func=lambda x: TRAD["InternetService"][x])
        op = ["No", "Yes"] if net != "No" else ["No internet service"]
        seg = st.selectbox("Segurança online", op)
        bkp = st.selectbox("Backup online", op)
        prot = st.selectbox("Proteção de dispositivo", op)
        sup = st.selectbox("Suporte técnico", op)
        stv = st.selectbox("Streaming TV", op)
        smv = st.selectbox("Streaming filmes", op)
    with c3:
        st.markdown("**Cobrança**")
        mensal = st.slider("Cobrança mensal (US$)", 18.0, 119.0, 70.0, 0.5)
        total = st.number_input("Cobrança total acumulada (US$)", 0.0, 9000.0, float(round(mensal * max(tenure, 0), 2)), 10.0)

    cliente = pd.DataFrame([{
        "tenure": tenure, "MonthlyCharges": mensal, "TotalCharges": total, "gender": genero, "SeniorCitizen": sen,
        "Partner": parceiro, "Dependents": dep, "PhoneService": tel, "MultipleLines": linhas, "InternetService": net,
        "OnlineSecurity": seg, "OnlineBackup": bkp, "DeviceProtection": prot, "TechSupport": sup, "StreamingTV": stv,
        "StreamingMovies": smv, "Contract": contrato, "PaperlessBilling": fatura, "PaymentMethod": pagamento,
    }])[FEATURES]
    prob = float(pipe.predict_proba(cliente)[0, 1])
    faixa, cor = ("Baixo", "#2E8B57") if prob < 0.3 else ("Médio", "#E0A800") if prob < 0.6 else ("Alto", COR_SIM)

    g = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number={"suffix": "%"},
                               title={"text": f"Risco de churn: {faixa}"},
                               gauge={"axis": {"range": [0, 100]}, "bar": {"color": cor},
                                      "steps": [{"range": [0, 30], "color": "#e6f4ea"},
                                                {"range": [30, 60], "color": "#fff4d6"},
                                                {"range": [60, 100], "color": "#fbe3e0"}]}))
    g.update_layout(height=300, margin=dict(t=60, b=0))
    a, b = st.columns([1, 1])
    a.plotly_chart(g, width="stretch")
    with b:
        st.markdown("**E se o cliente migrasse de contrato?**")
        cen = []
        for cont in ["Month-to-month", "One year", "Two year"]:
            tmp = cliente.copy()
            tmp["Contract"] = cont
            cen.append({"Contrato": TRAD["Contract"][cont], "Prob. de churn": float(pipe.predict_proba(tmp)[0, 1])})
        cen = pd.DataFrame(cen)
        fig = px.bar(cen, x="Contrato", y="Prob. de churn", text=cen["Prob. de churn"].map(lambda v: f"{v:.1%}".replace(".", ",")),
                     color_discrete_sequence=[COR_SIM])
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        st.caption("Simulação associativa: mostra o que o modelo estima, não o efeito causal de oferecer um contrato.")

# ------------------------------------------------------------------ Dados
with aba5:
    bruto = carregar_bruto()
    q = relatorio_qualidade(bruto)
    st.subheader("Qualidade dos dados")
    k = st.columns(5)
    k[0].metric("Registros", f"{q['registros']:,}".replace(",", "."))
    k[1].metric("Variáveis", q["variaveis"])
    k[2].metric("IDs duplicados", q["ids_duplicados"])
    k[3].metric("TotalCharges ausentes", q["totalcharges_ausentes"])
    k[4].metric("…com tenure = 0", q["ausentes_com_tenure_zero"])
    st.info("Os 11 valores ausentes de TotalCharges são todos de clientes com tenure = 0 (ausência estrutural) e foram "
            "imputados com 0. “No internet service” e “No phone service” são categorias válidas, não ausências.")

    st.markdown("**Detecção de outliers pelo método IQR**")
    out = pd.DataFrame({v: outliers_iqr(df[v]) for v in ["tenure", "MonthlyCharges", "TotalCharges"]}).T
    st.dataframe(out.style.format({c: "{:,.2f}" for c in out.columns[:-1]} | {"Nº de outliers": "{:.0f}"}), width="stretch")

    st.markdown("**Resumo estatístico**")
    st.dataframe(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().T.style.format("{:,.2f}"), width="stretch")

    st.subheader("Dicionário de dados")
    st.dataframe(DICIONARIO, width="stretch", hide_index=True)

    st.subheader("Base de dados")
    st.dataframe(f.drop(columns=["ChurnBin", "SeniorCitizenTxt"]).head(500), width="stretch")
    st.download_button("⬇️ Baixar base filtrada (CSV)", f.drop(columns=["ChurnBin", "SeniorCitizenTxt"]).to_csv(index=False).encode(),
                       "telco_filtrado.csv", "text/csv")

st.divider()
st.caption("Fonte dos dados: IBM Telco Customer Churn. Ferramentas de IA foram usadas como apoio ao desenvolvimento, "
           "com verificação e responsabilidade da equipe.")
