import pandas as pd
from statsmodels.tsa.stattools import adfuller

def verificar_estacionariedade(serie, nome="Serie"):
    """
    Realiza o teste Augmented Dickey-Fuller para verificar estacionaridade.
    Retorna True se estacionária (p-value < 0.05), False caso contrário.
    """
    resultado = adfuller(serie.dropna())
    print(f'Teste ADF para {nome}:')
    print(f'   Estatística ADF: {resultado[0]}')
    print(f'   p-value: {resultado[1]}')
    
    if resultado[1] <= 0.05:
        print("   Resultado: Estacionária")
        return True, resultado[1]
    else:
        print("   Resultado: Não Estacionária")
        return False, resultado[1]

def tornar_estacionaria(df, coluna_alvo='Soja', limite=0.05):
    """
    Verifica a série alvo e aplica diferenciação se necessário para torná-la estacionária.
    Retorna o dataframe modificado e a ordem de diferenciação (d).
    """
    df_processado = df.copy()
    serie = df_processado[coluna_alvo]
    
    eh_estacionaria, p_valor = verificar_estacionariedade(serie, coluna_alvo)
    d = 0
    
    while not eh_estacionaria and d < 2:
        d += 1
        print(f"Aplicando diferenciação de ordem {d} em {coluna_alvo}...")
        serie = serie.diff().dropna()
        eh_estacionaria, p_valor = verificar_estacionariedade(serie, f"{coluna_alvo}_diff_{d}")
        
    if d > 0:
        df_processado[f'{coluna_alvo}_diff'] = df_processado[coluna_alvo].diff()
        # Precisamos remover a primeira linha que vira NaN
        df_processado = df_processado.dropna()
        
    return df_processado, d
