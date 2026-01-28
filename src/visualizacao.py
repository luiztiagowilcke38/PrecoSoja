import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plotar_previsao(dados_treino, dados_teste, previsao, int_confianca, titulo="Projeção Preço Soja (CBOT)"):
    """
    Plota dados históricos, reais (teste) e previsão com intervalo de confiança.
    """
    plt.figure(figsize=(12, 6))
    
    # Histórico (últimos 2 anos para clareza)
    recorte_treino = dados_treino.iloc[-24:]
    plt.plot(recorte_treino.index, recorte_treino, label='Histórico (Treino)')
    
    # Teste (Real)
    if dados_teste is not None:
        plt.plot(dados_teste.index, dados_teste, label='Real (Teste)', color='green')
        
    # Previsão
    plt.plot(previsao.index, previsao, label='Previsão', color='red', linestyle='--')
    
    # Intervalo de Confiança
    plt.fill_between(previsao.index, 
                     int_confianca.iloc[:, 0], 
                     int_confianca.iloc[:, 1], 
                     color='pink', alpha=0.3, label='IC 95%')
    
    plt.title(titulo)
    plt.xlabel('Data')
    plt.ylabel('Preço (USD)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('output/grafico_projecao.png')
    print("Gráfico salvo em output/grafico_projecao.png")
    plt.close()

def plotar_importancia_variaveis(resultado_modelo):
    """
    Plota a importância das variáveis baseada nos coeficientes do modelo (t-values absolutos).
    """
    p_valores = resultado_modelo.pvalues
    params = resultado_modelo.params
    
    # Filtrar apenas variaveis exogenas
    params_exog = params[~params.index.str.contains('ar.|ma.|sigma')]
    
    if params_exog.empty:
        print("Sem variáveis exógenas para plotar importância.")
        return

    importancia = pd.DataFrame({
        'Coeficiente': params_exog,
        'Abs_TValue': resultado_modelo.tvalues[params_exog.index].abs()
    }).sort_values('Abs_TValue', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importancia['Abs_TValue'], y=importancia.index, palette='viridis')
    plt.title('Importância das Variáveis (t-value Absoluto)')
    plt.xlabel('Abs t-value (Importância)')
    plt.tight_layout()
    plt.savefig('output/importancia_variaveis.png')
    print("Gráfico salvo em output/importancia_variaveis.png")
    plt.close()
    
    # Salvar relatório em texto
    with open('output/relatorio_importancia.txt', 'w') as f:
        f.write("Relatório de Importância das Variáveis (Baseado no Modelo SARIMAX)\n")
        f.write("===============================================================\n\n")
        f.write(importancia.to_string())
    print("Relatório salvo em output/relatorio_importancia.txt")
