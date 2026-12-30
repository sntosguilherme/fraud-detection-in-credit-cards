# Detecção de fraude em transações de cartão de crédito

Projeto desenvolvido para a trilha Python para Dados e IA do Santander.

## O problema

O projeto investiga como identificar transações fraudulentas em uma base de cartões de crédito. Aproximadamente 0,17% das transações são fraudes; por isso, um modelo que classifica tudo como normal teria alta acurácia sem encontrar nenhuma fraude. A avaliação prioriza precisão, recall e F1 da classe fraude.

## Base de dados

A base é carregada diretamente no notebook pela [URL do dataset](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). A coluna `Class` indica transações normais (`0`) e fraudes (`1`); `Amount` contém o valor, `Time` representa o tempo e `V1` a `V28` são variáveis transformadas por PCA.

## Preparação

- Transformação de `Amount` com `np.log1p`.
- Divisão estratificada em 80% para treino e 20% para teste.
- Padronização das características com `StandardScaler` ajustado no treino.
- Comparação de undersampling e oversampling aplicados somente ao treino.

## Modelos e resultados

Comparação inicial no conjunto de teste, com limiar de 0,5 e métricas para a classe fraude:

| Modelo | Precisão | Recall | F1 |
| --- | ---: | ---: | ---: |
| Regressão logística | 0,060 | 0,918 | 0,113 |
| Random Forest | 0,928 | 0,786 | 0,851 |
| XGBoost | 0,785 | 0,857 | 0,820 |

A regressão logística encontrou mais fraudes, mas gerou mais falsos alarmes. O Random Forest teve o maior F1 nesta comparação.

## Ajuste e limiar

O Random Forest foi ajustado com `GridSearchCV` e um `Pipeline` que padroniza os dados dentro de cada divisão de validação. A busca usou recall e o limiar padrão de 0,5; a melhor configuração teve 50 árvores e profundidade máxima de 12, com recall médio de validação de 0,805.

Para explorar o compromisso entre fraudes encontradas e falsos alarmes, comparamos os dois limiares no modelo ajustado:

| Limiar | Precisão | Recall | F1 | Fraudes encontradas | Fraudes não detectadas | Falsos alarmes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,5 | 0,698 | 0,827 | 0,757 | 81 | 17 | 35 |
| 0,3 | 0,497 | 0,888 | 0,637 | 87 | 11 | 88 |

O limiar de 0,3 encontra mais seis fraudes, mas gera mais 53 falsos alarmes. O limiar de 0,5 tem maior F1; a escolha depende do custo de cada erro. O notebook mantém 0,3 como limiar exploratório.

**Limitação:** o conjunto de teste foi consultado durante a escolha do modelo e do limiar. Assim, os resultados apresentados são exploratórios; uma avaliação final independente exige um conjunto ainda não usado nessas escolhas.

## Explicabilidade com SHAP

O notebook usa SHAP para explicar o Random Forest ajustado. No gráfico de importância global, `V14`, `V12`, `V4` e `V10` aparecem entre as variáveis de maior influência média na amostra analisada. O beeswarm mostra a distribuição das contribuições, e o waterfall detalha a previsão de uma transação. Essas contribuições descrevem o modelo, sem estabelecer a causa da fraude.

## Escolhas em relação às aulas

Em relação às aulas, o projeto compara undersampling e oversampling, testa o Random Forest com limiar 0,3 e usa SHAP para explicar esse modelo.

## Como executar

Com Python e [uv](https://docs.astral.sh/uv/) instalados, execute na pasta do projeto:

```bash
uv sync
uv run jupyter lab
```

Abra `fraud-detection-in-credit-cards.ipynb` e execute as células em ordem. É necessário acesso à internet para carregar a base pela URL.
