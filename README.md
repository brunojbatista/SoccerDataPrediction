# Soccer Goals Predictor

Sistema de predição de total de gols em partidas de futebol usando Machine Learning.

## Requisitos

- Python 3.8+
- API Key gratuita do [football-data.org](https://www.football-data.org/client/register)

## Instalação

1. Clone o repositório e instale as dependências:

```bash
cd SoccerDataPrediction
pip install -r requirements.txt
```

2. Configure sua API Key:

```bash
# Crie um arquivo .env na raiz do projeto
echo "FOOTBALL_DATA_API_KEY=sua_api_key_aqui" > .env
```

## Uso

### 1. Coletar Dados

```bash
# Coletar uma temporada da Premier League
python main.py collect --competition PL --season 2023

# Coletar múltiplas temporadas
python main.py collect --competition PL --start-season 2021 --end-season 2023
```

Competições disponíveis:
- `PL` - Premier League (Inglaterra)
- `BL1` - Bundesliga (Alemanha)
- `SA` - Serie A (Itália)
- `PD` - La Liga (Espanha)
- `FL1` - Ligue 1 (França)
- `CL` - Champions League
- `BSA` - Brasileirão Série A

### 2. Gerar Features

```bash
python main.py features
```

### 3. Treinar Modelo

```bash
# Random Forest (padrão)
python main.py train

# Gradient Boosting
python main.py train --model gradient_boosting
```

### 4. Fazer Predições

```bash
python main.py predict --home "Arsenal" --away "Chelsea"
```

### Outros Comandos

```bash
# Listar times disponíveis
python main.py teams

# Ver informações do sistema
python main.py info
```

## Features Utilizadas

O modelo utiliza as seguintes features para predição:

- Média de gols marcados pelo time da casa (últimos 5 jogos em casa)
- Média de gols sofridos pelo time da casa (últimos 5 jogos em casa)
- Média de gols marcados pelo visitante (últimos 5 jogos fora)
- Média de gols sofridos pelo visitante (últimos 5 jogos fora)
- Médias gerais de cada time (casa + fora)
- Histórico de confronto direto

## Estrutura do Projeto

```
SoccerDataPrediction/
├── src/
│   ├── data_collector.py      # Coleta dados da API
│   ├── feature_engineering.py # Processa features para ML
│   ├── model_trainer.py       # Treina modelo de ML
│   └── predictor.py           # Faz predições
├── data/
│   └── matches.csv            # Dados históricos
├── models/
│   └── goals_model.pkl        # Modelo treinado
├── main.py                    # CLI principal
├── config.py                  # Configurações
├── requirements.txt           # Dependências
└── README.md
```

## Métricas do Modelo

O modelo é avaliado usando:
- **MAE** (Mean Absolute Error): Erro médio absoluto em gols
- **RMSE** (Root Mean Squared Error): Raiz do erro quadrático médio
- **R²**: Coeficiente de determinação

## Limitações

- A API gratuita tem limite de 10 requisições por minuto
- Recomendado coletar pelo menos 2-3 temporadas para melhor precisão
- O modelo não considera fatores externos (lesões, suspensões, etc.)

## Licença

MIT

