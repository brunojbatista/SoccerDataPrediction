"""
Módulo para engenharia de features para o modelo de ML.
"""
import os
import pandas as pd
import numpy as np
from typing import Tuple, Optional

import config


class FeatureEngineer:
    """Processa dados brutos e gera features para o modelo de ML"""
    
    def __init__(self, lookback: int = None):
        self.lookback = lookback or config.LOOKBACK_MATCHES
    
    def _calculate_team_stats(
        self, 
        df: pd.DataFrame, 
        team_id: int, 
        match_date: pd.Timestamp,
        is_home: bool
    ) -> dict:
        """
        Calcula estatísticas de um time baseado nos últimos N jogos.
        
        Args:
            df: DataFrame com histórico de partidas
            team_id: ID do time
            match_date: Data da partida para calcular
            is_home: Se queremos stats como mandante ou visitante
        
        Returns:
            Dicionário com estatísticas calculadas
        """
        # Filtrar jogos anteriores à data
        past_matches = df[df["date"] < match_date].copy()
        
        if is_home:
            team_matches = past_matches[past_matches["home_team_id"] == team_id]
            goals_scored = team_matches["home_goals"]
            goals_conceded = team_matches["away_goals"]
        else:
            team_matches = past_matches[past_matches["away_team_id"] == team_id]
            goals_scored = team_matches["away_goals"]
            goals_conceded = team_matches["home_goals"]
        
        # Pegar últimos N jogos
        team_matches = team_matches.tail(self.lookback)
        goals_scored = goals_scored.tail(self.lookback)
        goals_conceded = goals_conceded.tail(self.lookback)
        
        n_matches = len(team_matches)
        
        if n_matches == 0:
            return {
                "avg_goals_scored": np.nan,
                "avg_goals_conceded": np.nan,
                "avg_total_goals": np.nan,
                "cv_goals_scored": np.nan,
                "cv_goals_conceded": np.nan,
                "cv_total_goals": np.nan,
                "n_matches": 0
            }
        
        # Calcular médias
        avg_scored = goals_scored.mean()
        avg_conceded = goals_conceded.mean()
        total_goals = goals_scored.values + goals_conceded.values
        avg_total = total_goals.mean()
        
        # Calcular Coeficiente de Variacao (CV = std / mean * 100)
        # Usar valor pequeno para evitar divisao por zero
        cv_scored = (goals_scored.std() / avg_scored * 100) if avg_scored > 0 else 0
        cv_conceded = (goals_conceded.std() / avg_conceded * 100) if avg_conceded > 0 else 0
        cv_total = (total_goals.std() / avg_total * 100) if avg_total > 0 else 0
        
        return {
            "avg_goals_scored": avg_scored,
            "avg_goals_conceded": avg_conceded,
            "avg_total_goals": avg_total,
            "cv_goals_scored": cv_scored,
            "cv_goals_conceded": cv_conceded,
            "cv_total_goals": cv_total,
            "n_matches": n_matches
        }
    
    def _calculate_overall_team_stats(
        self, 
        df: pd.DataFrame, 
        team_id: int, 
        match_date: pd.Timestamp
    ) -> dict:
        """
        Calcula estatísticas gerais do time (casa + fora combinados).
        """
        past_matches = df[df["date"] < match_date].copy()
        
        # Jogos em casa
        home_matches = past_matches[past_matches["home_team_id"] == team_id]
        # Jogos fora
        away_matches = past_matches[past_matches["away_team_id"] == team_id]
        
        # Combinar todos os jogos
        all_matches = pd.concat([
            home_matches[["date", "home_goals", "away_goals"]].rename(
                columns={"home_goals": "scored", "away_goals": "conceded"}
            ),
            away_matches[["date", "away_goals", "home_goals"]].rename(
                columns={"away_goals": "scored", "home_goals": "conceded"}
            )
        ]).sort_values("date").tail(self.lookback)
        
        if len(all_matches) == 0:
            return {
                "overall_avg_scored": np.nan,
                "overall_avg_conceded": np.nan,
                "overall_avg_total": np.nan,
                "overall_cv_scored": np.nan,
                "overall_cv_conceded": np.nan,
                "overall_cv_total": np.nan
            }
        
        avg_scored = all_matches["scored"].mean()
        avg_conceded = all_matches["conceded"].mean()
        total = all_matches["scored"] + all_matches["conceded"]
        avg_total = total.mean()
        
        # Calcular CV
        cv_scored = (all_matches["scored"].std() / avg_scored * 100) if avg_scored > 0 else 0
        cv_conceded = (all_matches["conceded"].std() / avg_conceded * 100) if avg_conceded > 0 else 0
        cv_total = (total.std() / avg_total * 100) if avg_total > 0 else 0
        
        return {
            "overall_avg_scored": avg_scored,
            "overall_avg_conceded": avg_conceded,
            "overall_avg_total": avg_total,
            "overall_cv_scored": cv_scored,
            "overall_cv_conceded": cv_conceded,
            "overall_cv_total": cv_total
        }
    
    def _calculate_h2h_stats(
        self, 
        df: pd.DataFrame, 
        home_team_id: int, 
        away_team_id: int,
        match_date: pd.Timestamp
    ) -> dict:
        """
        Calcula estatísticas de confronto direto.
        """
        past_matches = df[df["date"] < match_date].copy()
        
        # Confrontos diretos (qualquer mando)
        h2h = past_matches[
            ((past_matches["home_team_id"] == home_team_id) & 
             (past_matches["away_team_id"] == away_team_id)) |
            ((past_matches["home_team_id"] == away_team_id) & 
             (past_matches["away_team_id"] == home_team_id))
        ].tail(self.lookback)
        
        if len(h2h) == 0:
            return {
                "h2h_avg_total_goals": np.nan,
                "h2h_n_matches": 0
            }
        
        return {
            "h2h_avg_total_goals": h2h["total_goals"].mean(),
            "h2h_n_matches": len(h2h)
        }
    
    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Gera features para todas as partidas do DataFrame.
        
        Args:
            df: DataFrame com partidas brutas
        
        Returns:
            DataFrame com features calculadas
        """
        print(f"Gerando features para {len(df)} partidas...")
        
        features_list = []
        
        for idx, row in df.iterrows():
            match_date = row["date"]
            home_team_id = row["home_team_id"]
            away_team_id = row["away_team_id"]
            
            # Stats do time da casa (como mandante)
            home_stats = self._calculate_team_stats(df, home_team_id, match_date, is_home=True)
            
            # Stats do time visitante (como visitante)
            away_stats = self._calculate_team_stats(df, away_team_id, match_date, is_home=False)
            
            # Stats gerais de cada time
            home_overall = self._calculate_overall_team_stats(df, home_team_id, match_date)
            away_overall = self._calculate_overall_team_stats(df, away_team_id, match_date)
            
            # Confronto direto
            h2h = self._calculate_h2h_stats(df, home_team_id, away_team_id, match_date)
            
            features = {
                "match_id": row["match_id"],
                "date": match_date,
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "home_team_id": home_team_id,
                "away_team_id": away_team_id,
                
                # Features do time da casa (jogando em casa)
                "home_avg_scored_home": home_stats["avg_goals_scored"],
                "home_avg_conceded_home": home_stats["avg_goals_conceded"],
                "home_cv_scored_home": home_stats["cv_goals_scored"],
                "home_cv_conceded_home": home_stats["cv_goals_conceded"],
                "home_cv_total_home": home_stats["cv_total_goals"],
                
                # Features do time visitante (jogando fora)
                "away_avg_scored_away": away_stats["avg_goals_scored"],
                "away_avg_conceded_away": away_stats["avg_goals_conceded"],
                "away_cv_scored_away": away_stats["cv_goals_scored"],
                "away_cv_conceded_away": away_stats["cv_goals_conceded"],
                "away_cv_total_away": away_stats["cv_total_goals"],
                
                # Features gerais
                "home_overall_avg_scored": home_overall["overall_avg_scored"],
                "home_overall_avg_conceded": home_overall["overall_avg_conceded"],
                "home_overall_cv_total": home_overall["overall_cv_total"],
                "away_overall_avg_scored": away_overall["overall_avg_scored"],
                "away_overall_avg_conceded": away_overall["overall_avg_conceded"],
                "away_overall_cv_total": away_overall["overall_cv_total"],
                
                # Confronto direto
                "h2h_avg_total_goals": h2h["h2h_avg_total_goals"],
                "h2h_n_matches": h2h["h2h_n_matches"],
                
                # Target (variável a prever)
                "total_goals": row["total_goals"]
            }
            
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        
        # Remover partidas sem dados suficientes
        feature_cols = [
            "home_avg_scored_home", "home_avg_conceded_home",
            "away_avg_scored_away", "away_avg_conceded_away",
            "home_overall_avg_scored", "away_overall_avg_scored"
        ]
        
        initial_count = len(features_df)
        features_df = features_df.dropna(subset=feature_cols)
        
        # Preencher H2H com média geral se não houver dados
        features_df["h2h_avg_total_goals"] = features_df["h2h_avg_total_goals"].fillna(
            features_df["total_goals"].mean()
        )
        
        print(f"Features geradas: {len(features_df)} partidas (removidas {initial_count - len(features_df)} sem dados suficientes)")
        
        return features_df
    
    def get_feature_columns(self) -> list:
        """Retorna lista de colunas que são features para o modelo"""
        return [
            "home_avg_scored_home",
            "home_avg_conceded_home", 
            "home_cv_scored_home",
            "home_cv_conceded_home",
            "home_cv_total_home",
            "away_avg_scored_away",
            "away_avg_conceded_away",
            "away_cv_scored_away",
            "away_cv_conceded_away",
            "away_cv_total_away",
            "home_overall_avg_scored",
            "home_overall_avg_conceded",
            "home_overall_cv_total",
            "away_overall_avg_scored",
            "away_overall_avg_conceded",
            "away_overall_cv_total",
            "h2h_avg_total_goals"
        ]
    
    def prepare_training_data(
        self, 
        features_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepara dados para treinamento do modelo.
        
        Returns:
            Tuple (X, y) com features e target
        """
        feature_cols = self.get_feature_columns()
        
        X = features_df[feature_cols].copy()
        y = features_df["total_goals"].copy()
        
        return X, y
    
    def save_features(self, df: pd.DataFrame, filepath: Optional[str] = None):
        """Salva features processadas em CSV"""
        filepath = filepath or config.FEATURES_FILE
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"Features salvas em {filepath}")
    
    def load_features(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """Carrega features do CSV"""
        filepath = filepath or config.FEATURES_FILE
        df = pd.read_csv(filepath)
        df["date"] = pd.to_datetime(df["date"])
        return df


def main():
    """Função para teste do módulo"""
    from data_collector import FootballDataCollector
    
    # Carregar dados existentes
    collector = FootballDataCollector()
    
    try:
        df = collector.load_from_csv()
    except FileNotFoundError:
        print("Erro: Execute primeiro 'python main.py collect' para coletar dados")
        return
    
    # Gerar features
    engineer = FeatureEngineer()
    features_df = engineer.generate_features(df)
    
    if not features_df.empty:
        engineer.save_features(features_df)
        
        print("\nExemplo de features:")
        print(features_df[engineer.get_feature_columns() + ["total_goals"]].head())
        
        print(f"\nCorrelação das features com total_goals:")
        for col in engineer.get_feature_columns():
            corr = features_df[col].corr(features_df["total_goals"])
            print(f"  {col}: {corr:.3f}")


if __name__ == "__main__":
    main()

