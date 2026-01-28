import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

def treinar_sarimax(df_treino, coluna_alvo='Soja', colunas_exogenas=None, ordem=(1,1,1), ordem_sazonal=(1,1,1,12)):
    """
    Treina o modelo SARIMAX.
    """
    if colunas_exogenas is None:
        exog_treino = None
    else:
        exog_treino = df_treino[colunas_exogenas]
        
    print(f"Treinando SARIMAX com ordem={ordem} e ordem_sazonal={ordem_sazonal}...")
    
    # Tratamento de NaNs nos exógenos se ainda existirem
    if exog_treino is not None:
        # Verificar alinhamento
        idx_comum = df_treino.index.intersection(exog_treino.index)
        y = df_treino.loc[idx_comum, coluna_alvo]
        X = exog_treino.loc[idx_comum]
    else:
        y = df_treino[coluna_alvo]
        X = None
        
    modelo = SARIMAX(y, exog=X, order=ordem, seasonal_order=ordem_sazonal, 
                    enforce_stationarity=False, enforce_invertibility=False)
    
    resultados = modelo.fit(disp=False)
    print("Modelo Treinado.")
    print(resultados.summary())
    
    return resultados

def prever_sarimax(resultado_modelo, passos, exog_futuro=None):
    """
    Gera previsões futuras.
    """
    if exog_futuro is None:
        previsao = resultado_modelo.get_forecast(steps=passos)
    else:
        previsao = resultado_modelo.get_forecast(steps=passos, exog=exog_futuro)
        
    media_prevista = previsao.predicted_mean
    int_confianca = previsao.conf_int()
    
    return media_prevista, int_confianca
