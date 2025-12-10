"""
Módulo para coleta de dados da API football-data.org
"""
import os
import time
import requests
import pandas as pd
from typing import Optional

import config


class FootballDataCollector:
    """Cliente para coletar dados da API football-data.org"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or config.API_KEY
        self.base_url = config.API_BASE_URL
        self.headers = {"X-Auth-Token": self.api_key}
        self._last_request_time = 0
    
    def _rate_limit(self):
        """Aplica rate limiting para respeitar limites da API"""
        elapsed = time.time() - self._last_request_time
        if elapsed < config.REQUEST_DELAY:
            time.sleep(config.REQUEST_DELAY - elapsed)
        self._last_request_time = time.time()
    
    def _make_request(self, endpoint: str) -> dict:
        """Faz requisição à API com rate limiting"""
        self._rate_limit()
        url = f"{self.base_url}{endpoint}"
        
        response = requests.get(url, headers=self.headers)
        
        if response.status_code == 200:
            return response.json()
        elif response.status_code == 429:
            print("Rate limit atingido. Aguardando 60 segundos...")
            time.sleep(60)
            return self._make_request(endpoint)
        else:
            raise Exception(f"Erro na API: {response.status_code} - {response.text}")
    
    def get_competitions(self) -> list:
        """Lista competições disponíveis"""
        data = self._make_request("/competitions")
        return data.get("competitions", [])
    
    def get_matches(self, competition: str, season: int, status: str = "FINISHED") -> list:
        """
        Busca partidas de uma competição/temporada.
        
        Args:
            competition: Código da competição (ex: 'PL', 'BL1')
            season: Ano da temporada (ex: 2023 para 2023/24)
            status: Status das partidas (FINISHED, SCHEDULED, etc.)
        
        Returns:
            Lista de partidas
        """
        endpoint = f"/competitions/{competition}/matches?season={season}&status={status}"
        data = self._make_request(endpoint)
        return data.get("matches", [])
    
    def get_team_matches(self, team_id: int, limit: int = 50) -> list:
        """Busca últimas partidas de um time"""
        endpoint = f"/teams/{team_id}/matches?status=FINISHED&limit={limit}"
        data = self._make_request(endpoint)
        return data.get("matches", [])
    
    def collect_season_data(self, competition: str, season: int) -> pd.DataFrame:
        """
        Coleta todos os dados de uma temporada e retorna DataFrame.
        
        Args:
            competition: Código da competição
            season: Ano da temporada
        
        Returns:
            DataFrame com dados das partidas
        """
        print(f"Coletando dados: {config.COMPETITIONS.get(competition, competition)} - {season}/{season+1}")
        
        matches = self.get_matches(competition, season)
        
        if not matches:
            print("Nenhuma partida encontrada.")
            return pd.DataFrame()
        
        records = []
        for match in matches:
            score = match.get("score", {})
            full_time = score.get("fullTime", {})
            
            # Pular partidas sem placar
            if full_time.get("home") is None or full_time.get("away") is None:
                continue
            
            record = {
                "match_id": match.get("id"),
                "date": match.get("utcDate"),
                "competition": competition,
                "season": season,
                "matchday": match.get("matchday"),
                "home_team_id": match["homeTeam"].get("id"),
                "home_team": match["homeTeam"].get("name"),
                "away_team_id": match["awayTeam"].get("id"),
                "away_team": match["awayTeam"].get("name"),
                "home_goals": full_time.get("home"),
                "away_goals": full_time.get("away"),
                "total_goals": full_time.get("home", 0) + full_time.get("away", 0),
            }
            records.append(record)
        
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        
        print(f"Coletadas {len(df)} partidas.")
        return df
    
    def collect_multiple_seasons(
        self, 
        competition: str, 
        start_season: int, 
        end_season: int
    ) -> pd.DataFrame:
        """
        Coleta dados de múltiplas temporadas.
        
        Args:
            competition: Código da competição
            start_season: Primeira temporada (ex: 2021)
            end_season: Última temporada (ex: 2023)
        
        Returns:
            DataFrame concatenado com todas as temporadas
        """
        all_data = []
        
        for season in range(start_season, end_season + 1):
            try:
                df = self.collect_season_data(competition, season)
                if not df.empty:
                    all_data.append(df)
            except Exception as e:
                print(f"Erro ao coletar temporada {season}: {e}")
        
        if not all_data:
            return pd.DataFrame()
        
        combined = pd.concat(all_data, ignore_index=True)
        return combined
    
    def save_to_csv(self, df: pd.DataFrame, filepath: Optional[str] = None):
        """Salva DataFrame em CSV"""
        filepath = filepath or config.MATCHES_FILE
        
        # Criar diretório se não existir
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Se arquivo existe, concatenar dados novos
        if os.path.exists(filepath):
            existing = pd.read_csv(filepath)
            combined = pd.concat([existing, df], ignore_index=True)
            # Remover duplicatas baseado no match_id
            combined = combined.drop_duplicates(subset=["match_id"], keep="last")
            combined.to_csv(filepath, index=False)
            print(f"Dados atualizados em {filepath} ({len(combined)} partidas total)")
        else:
            df.to_csv(filepath, index=False)
            print(f"Dados salvos em {filepath} ({len(df)} partidas)")
    
    def load_from_csv(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """Carrega dados do CSV"""
        filepath = filepath or config.MATCHES_FILE
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")
        
        df = pd.read_csv(filepath)
        df["date"] = pd.to_datetime(df["date"])
        return df


def main():
    """Função para teste rápido do módulo"""
    if not config.API_KEY:
        print("ERRO: Configure FOOTBALL_DATA_API_KEY no arquivo .env")
        print("Registre-se em: https://www.football-data.org/client/register")
        return
    
    collector = FootballDataCollector()
    
    # Exemplo: coletar Premier League 2023/24
    df = collector.collect_season_data("PL", 2023)
    
    if not df.empty:
        collector.save_to_csv(df)
        print("\nPrimeiras partidas:")
        print(df.head())
        print(f"\nMédia de gols por jogo: {df['total_goals'].mean():.2f}")


if __name__ == "__main__":
    main()

