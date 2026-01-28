import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def baixar_dados_financeiros(data_inicio, data_fim):
    """
    Baixa dados financeiros do Yahoo Finance.
    Tickers:
    - ZS=F: Futuros de Soja
    - CL=F: Futuros de Petróleo (Crude Oil)
    - BRL=X: Taxa de Câmbio USD/BRL
    """
    tickers = {
        'Soja': 'ZS=F',
        'Petroleo': 'CL=F',
        'USD_BRL': 'BRL=X'
    }
    
    dados = pd.DataFrame()
    
    for nome, ticker in tickers.items():
        print(f"Baixando dados para {nome} ({ticker})...")
        df = yf.download(ticker, start=data_inicio, end=data_fim)
        if not df.empty:
            # yfinance retorna MultiIndex às vezes, queremos 'Close'
            if isinstance(df.columns, pd.MultiIndex):
                try:
                   serie = df['Close'][ticker]
                except KeyError:
                   serie = df['Close'].iloc[:, 0] # Fallback
            else:
                serie = df['Close']
            
            serie.name = nome
            dados = dados.join(serie, how='outer')
        else:
            print(f"Aviso: Dados não encontrados para {nome}")

    return dados

def gerar_dados_climaticos_sinteticos(indice_datas):
    """
    Gera dados climáticos sintéticos realistas para MT e Midwest.
    Inclui sazonalidade e ruído estocástico.
    """
    np.random.seed(42)
    n = len(indice_datas)
    
    # Sazonalidade anual (aproximada)
    t = np.arange(n)
    sazonalidade = np.sin(2 * np.pi * t / 365)
    
    # Precipitação (mm) - MT (Chuvas no verão, seco no inverno)
    precipitacao_mt = 150 + 100 * sazonalidade + np.random.normal(0, 30, n)
    precipitacao_mt = np.maximum(precipitacao_mt, 0) # Não existe precipitação negativa
    
    # Precipitação (mm) - Meio-Oeste (Chuvas distribuídas, pico na primavera/verão)
    # Padrão sazonal do Midwest com deslocamento diferente
    sazonalidade_midwest = np.sin(2 * np.pi * t / 365 - np.pi/4)
    precipitacao_midwest = 100 + 50 * sazonalidade_midwest + np.random.normal(0, 20, n)
    precipitacao_midwest = np.maximum(precipitacao_midwest, 0)
    
    # Anomalia de Temperatura (C) - Variando em torno de 0
    anomalia_temp_mt = np.random.normal(0, 1.5, n) + 0.5 * sazonalidade
    anomalia_temp_midwest = np.random.normal(0, 1.5, n) + 0.5 * sazonalidade_midwest
    
    # Baltic Dry Index (BDI) - Volátil, correlacionado com economia global (random walk)
    bdi = 1500 + np.cumsum(np.random.normal(0, 20, n))
    bdi = np.maximum(bdi, 100) # Minimo BDI
    
    dados = pd.DataFrame(index=indice_datas)
    dados['Precipitacao_MT'] = precipitacao_mt
    dados['Precipitacao_Midwest'] = precipitacao_midwest
    dados['Anomalia_Temp_MT'] = anomalia_temp_mt
    dados['Anomalia_Temp_Midwest'] = anomalia_temp_midwest
    dados['BDI'] = bdi
    
    return dados

def carregar_e_consolidar_dados(data_inicio='2015-01-01'):
    data_fim = datetime.now().strftime('%Y-%m-%d')
    
    # 1. Dados Financeiros
    dados_financeiros = baixar_dados_financeiros(data_inicio, data_fim)
    
    # Limpeza básica e preenchimento de feriados (forward fill)
    dados_financeiros = dados_financeiros.ffill().bfill()
    
    # 2. Dados Climáticos e Exógenos Sintéticos
    # Usamos o índice dos dados financeiros como base
    dados_processados = gerar_dados_climaticos_sinteticos(dados_financeiros.index)
    
    # Juntar tudo
    df_final = dados_financeiros.join(dados_processados, how='inner')
    
    # 3. Engenharia de Features (Lags Climáticos)
    # Lag de 3 a 6 meses para variáveis climáticas
    # Vamos resamplear para MENSAL (Média) para facilitar análise de longo prazo e lags
    df_mensal = df_final.resample('ME').mean()
    
    colunas_climaticas = ['Precipitacao_MT', 'Precipitacao_Midwest', 'Anomalia_Temp_MT', 'Anomalia_Temp_Midwest']
    
    for var in colunas_climaticas:
        df_mensal[f'{var}_lag3'] = df_mensal[var].shift(3)
        df_mensal[f'{var}_lag6'] = df_mensal[var].shift(6)
        
    # Remover NaNs gerados pelos lags
    df_mensal = df_mensal.dropna()
    
    return df_mensal

if __name__ == "__main__":
    df = carregar_e_consolidar_dados()
    print("Dataset consolidado (início):")
    print(df.head())
    df.to_csv('data/dados_consolidados.csv')
    print("Dados salvos em data/dados_consolidados.csv")
