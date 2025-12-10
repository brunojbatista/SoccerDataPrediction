"""
Configurações do projeto Soccer Goals Predictor.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Configuration
API_KEY = os.getenv("FOOTBALL_DATA_API_KEY", "7cbbd63f4cc949029615713e809f9937")
API_BASE_URL = "https://api.football-data.org/v4"

# Rate limiting (API gratuita: 10 requisições/minuto)
REQUEST_DELAY = 6  # segundos entre requisições

# Competições disponíveis (códigos da API)
COMPETITIONS = {
    "PL": "Premier League",
    "BL1": "Bundesliga",
    "SA": "Serie A",
    "PD": "La Liga",
    "FL1": "Ligue 1",
    "CL": "Champions League",
    "BSA": "Brasileirão Série A",
}

# Paths
DATA_DIR = "data"
MODELS_DIR = "models"
MATCHES_FILE = os.path.join(DATA_DIR, "matches.csv")
FEATURES_FILE = os.path.join(DATA_DIR, "features.csv")
MODEL_FILE = os.path.join(MODELS_DIR, "goals_model.pkl")

# Model parameters
LOOKBACK_MATCHES = 5  # Número de jogos anteriores para calcular médias
TEST_SIZE = 0.2  # Proporção de dados para teste
RANDOM_STATE = 42

