# B3 Quant Lab

Um laboratório para responder a uma pergunta que quase todo curso de trading evita: **estratégias de timing batem o buy-and-hold na B3 quando você testa direito?**

"Testar direito" aqui quer dizer três coisas. Os parâmetros são escolhidos só com dados do passado e avaliados no semestre seguinte (walk-forward). Cada operação paga emolumentos, slippage e 15% de IR sobre o lucro mensal, com compensação de prejuízo como manda a Receita. E, quando a estratégia está fora do mercado, o dinheiro rende CDI, porque no Brasil ficar parado não é ficar no zero.

## O que tem dentro

| Módulo | Papel |
|---|---|
| `data.py` | Cotações ajustadas (yfinance, com cache), CDI da série 12 do SGS/Banco Central, séries sintéticas |
| `features.py` | Médias, RSI, momentum, volatilidade, matriz de features para ML |
| `strategies.py` | Cruzamento de médias, filtro de tendência, momentum, reversão por RSI, rompimento de Donchian |
| `backtest.py` | Simulador long-only com custos da B3, IR mensal, compensação de prejuízo e isenção de R$ 20 mil opcional |
| `validation.py` | Walk-forward, comparação entre estratégias e o experimento de mineração de dados |
| `ml.py` | Regressão logística e random forest em janelas expansivas, com purga para evitar vazamento |

## O experimento de controle

Antes de olhar dados reais, o projeto roda as mesmas estratégias em 50 passeios aleatórios, séries onde por construção não existe nada a prever. Em cada série, escolhe a melhor combinação de estratégia e parâmetro na primeira metade e mede na segunda.

Com 50 séries, o campeão do treino teve Sharpe médio de 0,77 in-sample e caiu para 0,06 fora da amostra, abaixo do buy-and-hold (0,21). Esse número é a régua: qualquer resultado em dados reais precisa superar o que a sorte sozinha já entrega quando se testa muita coisa.

## Como rodar

```bash
git clone <seu-repo> && cd b3-quant-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
jupyter notebook notebooks/
```

O notebook `01_timing_vs_buy_and_hold.ipynb` faz a análise completa em BOVA11. Troque `TICKER` para testar outros ativos.

## Resultados

BOVA11, com parâmetros escolhidos em walk-forward e teste de jan/2015 a nov/2026, partindo de R$ 100 mil:

| Estratégia | Retorno anual | Sharpe sobre CDI | Queda máxima | Patrimônio final |
|---|---|---|---|---|
| Cruzamento de médias (10/50) | 14,2% | 0,31 | -21% | R$ 478 mil |
| Momentum de série temporal | 12,8% | 0,24 | -16% | R$ 412 mil |
| Buy-and-hold | 11,8% | 0,18 | -47% | R$ 369 mil (R$ 329 mil liquidado) |
| CDI líquido de IR | | | | R$ 278 mil |

O cruzamento de médias ficou em primeiro e caiu menos da metade no pior momento, mas ainda não dá para dizer que ele é melhor de verdade. O teste estatístico mostra 28% de chance de a vantagem ser sorte, e grande parte do ganho veio de um único ano, 2020, quando a estratégia saiu do mercado antes da queda da Covid. Os modelos de machine learning não conseguiram prever a direção do preço. As conclusões completas estão na seção 7 do notebook 01, e o próximo passo é testar a mesma estratégia em outras ações da B3.

## Limitações

O simulador é long-only e não opera vendido. O rendimento do CDI entra sem desconto de IR. Slippage é uma estimativa fixa de 0,05%, otimista para ações menos líquidas. Escolher ativos que existem hoje introduz viés de sobrevivência. E nada aqui é recomendação de investimento.
