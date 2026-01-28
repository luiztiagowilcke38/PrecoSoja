# Modelo de Previsão de Preço da Soja (CBOT)

## Autor: Luiz Tiago Wilcke

Este projeto implementa um modelo quantitativo em Python para prever o preço da soja (CBOT), integrando variáveis climáticas, geopolíticas e macroeconômicas.

## Visão Geral

O modelo utiliza algoritmos de séries temporais (SARIMAX) para capturar a sazonalidade e o impacto de variáveis exógenas no preço da commodity. 

As seguintes variáveis são consideradas:
1.  **Variáveis Climáticas**: Precipitação e anomalias de temperatura (Mato Grosso e Meio-Oeste dos EUA), com lags de 3 a 6 meses.
2.  **Variáveis Macroeconômicas**: Taxa de câmbio USD/BRL e preço do petróleo.
3.  **Variáveis de Logística**: Índice de frete marítimo (Baltic Dry Index - BDI).

*Nota: Alguns dados climáticos e específicos são gerados sinteticamente neste projeto para fins de demonstração, devido à indisponibilidade de APIs públicas gratuitas para histórico detalhado dessas regiões específicas.*

## Estrutura do Projeto

- `data/`: Armazena os datasets (baixados e processados).
- `src/`: Código fonte modular em Português.
    - `carregamento_dados.py`: Coleta do Yahoo Finance e geração de dados sintéticos.
    - `processamento.py`: Testes de estacionariedade (Dickey-Fuller) e tratamento.
    - `modelo.py`: Implementação do SARIMAX.
    - `visualizacao.py`: Geração de gráficos e relatórios.
- `output/`: Contém os gráficos gerados e relatórios de importância.
- `principal.py`: Script principal para executar o pipeline completo.

## Instalação e Execução

1.  Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```

2.  Execute o script principal:
    ```bash
    python principal.py
    ```

3.  Verifique os resultados na pasta `output/`.

## Requisitos Técnicos Atendidos

- **Algoritmo**: SARIMAX com variáveis exógenas.
- **Tratamento de Dados**: Verificação de estacionariedade (ADF Test).
- **Output**: Gráfico de projeção com bandas de confiança (95%) e relatório de importância das variáveis.
- **Linguagem**: Python, com variáveis e arquivos em Português.

## Formulação Matemática do Modelo (SARIMAX)

O modelo SARIMAX $(p, d, q) \times (P, D, Q)_S$ com variáveis exógenas é dado pela seguinte equação:

$$
\phi_p(L) \tilde{\phi}_P(L^S) \Delta^d \Delta_S^D y_t = A(t) + \beta X_t + \theta_q(L) \tilde{\theta}_Q(L^S) \epsilon_t
$$

Onde:
- $y_t$: Variável dependente (Preço da Soja) no tempo $t$.
- $X_t$: Vetor de variáveis exógenas (Clima, Câmbio, Petróleo, BDI).
- $\beta$: Coeficientes das variáveis exógenas.
- $\epsilon_t$: Termo de erro (ruído branco).
- $\phi_p(L)$: Polinômio auto-regressivo (AR) de ordem $p$.
- $\theta_q(L)$: Polinômio de média móvel (MA) de ordem $q$.
- $\tilde{\phi}_P(L^S)$ e $\tilde{\theta}_Q(L^S)$: Polinômios sazonais AR e MA.
- $\Delta^d$: Operador de diferenciação de ordem $d$.
- $\Delta_S^D$: Operador de diferenciação sazonal de ordem $D$.
- $L$: Operador de defasagem (Lag), tal que $L^k y_t = y_{t-k}$.

Neste projeto, utilizamos uma configuração base $(1, 1, 1) \times (1, 1, 1, 12)_{30}$ (mensal aproximado) ou ajustado conforme a frequência dos dados.

