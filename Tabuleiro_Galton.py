import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Tabuleiro de Galton", layout="wide")

st.header("Simulação do Tabuleiro de Galton (Quincunx)")

st.sidebar.subheader("Parâmetros do Experimento")
num_bolas = st.sidebar.slider("Número de Bolas (N)", 100, 20000, 2000, step=100)
num_niveis = st.sidebar.slider("Número de Níveis de Pregos (k)", 4, 30, 10)
seed = st.sidebar.number_input("Semente Aleatória (Seed)", value=42, step=1)

np.random.seed(int(seed))

# Cada prego representa uma escolha binária: 0 (esquerda) ou 1 (direita)
# A posição final da bola é a soma dos desvios para a direita
passos = np.random.binomial(1, 0.5, size=(num_bolas, num_niveis))
posicoes_finais = np.sum(passos, axis=1)

# Contagem de bolas em cada recipiente (de 0 até k)
bins = np.arange(0, num_niveis + 2) - 0.5
contagens, _ = np.histogram(posicoes_finais, bins=bins)

# Média e desvio padrão teóricos da Binomial(k, 0.5)
p = 0.5
media_teorica = num_niveis * p
desvio_padrao_teorico = np.sqrt(num_niveis * p * (1 - p))

# Cálculo da Curva Normal teórica ajustada à escala das bolas
x_normal = np.linspace(0, num_niveis, 200)
pdf_normal = (1 / (desvio_padrao_teorico * np.sqrt(2 * np.pi))) * np.exp(
    -0.5 * ((x_normal - media_teorica) / desvio_padrao_teorico) ** 2
)
y_normal = pdf_normal * num_bolas

fig = go.Figure()

# Histograma da simulação
fig.add_trace(
    go.Bar(
        x=np.arange(0, num_niveis + 1),
        y=contagens,
        name="Bolas nos Recipientes",
        marker_color="royalblue",
        opacity=0.7,
    )
)

# Sobreposição da Curva Gaussiana
fig.add_trace(
    go.Scatter(
        x=x_normal,
        y=y_normal,
        mode="lines",
        name="Curva Normal Teórica",
        line=dict(color="red", width=3),
    )
)

fig.update_layout(
    height=550,
    title=f"Distribuição Resultante para {num_niveis} Níveis de Pregos",
    xaxis_title="Índice do Recipiente (Número de desvios à direita)",
    yaxis_title="Quantidade de Bolas",
    bargap=0.1,
    hovermode="x unified",
)

col1, col2 = st.columns([2, 1])

with col1:
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.metric("Total de Bolas (N)", f"{num_bolas:,}")
    st.metric("Média Amostral", f"{np.mean(posicoes_finais):.2f}")
    st.metric("Média Teórica (μ)", f"{media_teorica:.2f}")
    st.metric("Desvio Padrão Amostral", f"{np.std(posicoes_finais):.2f}")
    st.metric("Desvio Padrão Teórico (σ)", f"{desvio_padrao_teorico:.2f}")

    st.write("**Conexão Teórica:**")
    st.latex(r"X \sim \text{Binomial}(k, 0.5)")
    st.latex(r"\mu = k \cdot p = \frac{k}{2}")
    st.latex(r"\sigma = \sqrt{k \cdot p \cdot (1-p)} = \frac{\sqrt{k}}{2}")
    st.write(
        "Pelo **Teorema do Limite Central**, à medida que o número de níveis ($k$) aumenta, a distribuição das combinações do **Triângulo de Pascal** converge para a **Curva Gaussiana**."
    )