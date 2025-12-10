"""
Módulo para fazer predições de gols em partidas.
"""
import os
import json
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple

import config
from src.data_collector import FootballDataCollector
from src.feature_engineering import FeatureEngineer
from src.model_trainer import GoalsPredictor


class MatchPredictor:
    """Faz predições de total de gols para partidas específicas"""
    
    # Operacoes para aplicar features geradas
    BINARY_OPS = {
        "add": lambda a, b: a + b,
        "subtract": lambda a, b: a - b,
        "multiply": lambda a, b: a * b,
        "divide": lambda a, b: np.where(b != 0, a / b, 0),
        "max": lambda a, b: np.maximum(a, b),
        "min": lambda a, b: np.minimum(a, b),
        "avg": lambda a, b: (a + b) / 2,
    }
    
    UNARY_OPS = {
        "log": lambda x: np.log1p(np.abs(x)),
        "sqrt": lambda x: np.sqrt(np.abs(x)),
        "square": lambda x: x ** 2,
        "cube": lambda x: x ** 3,
        "inverse": lambda x: np.where(x != 0, 1 / x, 0),
        "abs": lambda x: np.abs(x),
        "sign": lambda x: np.sign(x),
    }
    
    def __init__(self):
        self.model = None
        self.engineer = FeatureEngineer()
        self.collector = FootballDataCollector()
        self.matches_df = None
        self.feature_registry = None
    
    def load_model(self, filepath: Optional[str] = None) -> bool:
        """Carrega o modelo treinado"""
        try:
            self.model = GoalsPredictor.load(filepath)
            print("Modelo carregado com sucesso!")
            
            # Usar formulas do modelo se disponiveis
            if hasattr(self.model, 'feature_formulas') and self.model.feature_formulas:
                self.feature_registry = {"features": self.model.feature_formulas}
            else:
                # Fallback: tentar carregar registry de features
                registry_path = os.path.join(config.DATA_DIR, "features_registry.json")
                if os.path.exists(registry_path):
                    with open(registry_path, "r", encoding="utf-8") as f:
                        self.feature_registry = json.load(f)
            
            return True
        except FileNotFoundError:
            print("Erro: Modelo nao encontrado. Execute 'python main.py train' primeiro.")
            return False
    
    def load_data(self, filepath: Optional[str] = None) -> bool:
        """Carrega dados históricos de partidas"""
        try:
            self.matches_df = self.collector.load_from_csv(filepath)
            print(f"Dados carregados: {len(self.matches_df)} partidas")
            return True
        except FileNotFoundError:
            print("Erro: Dados não encontrados. Execute 'python main.py collect' primeiro.")
            return False
    
    def find_team(self, team_name: str) -> Optional[Dict[str, Any]]:
        """
        Busca um time pelo nome (busca parcial).
        
        Returns:
            Dicionário com id e nome do time, ou None se não encontrado
        """
        if self.matches_df is None:
            return None
        
        # Buscar em times da casa e visitantes
        all_teams = pd.concat([
            self.matches_df[["home_team_id", "home_team"]].rename(
                columns={"home_team_id": "id", "home_team": "name"}
            ),
            self.matches_df[["away_team_id", "away_team"]].rename(
                columns={"away_team_id": "id", "away_team": "name"}
            )
        ]).drop_duplicates()
        
        # Busca case-insensitive
        matches = all_teams[
            all_teams["name"].str.lower().str.contains(team_name.lower())
        ]
        
        if len(matches) == 0:
            return None
        elif len(matches) == 1:
            return matches.iloc[0].to_dict()
        else:
            # Retornar a correspondência mais próxima (menor nome)
            matches = matches.sort_values(by="name", key=lambda x: x.str.len())
            return matches.iloc[0].to_dict()
    
    def list_teams(self) -> pd.DataFrame:
        """Lista todos os times disponíveis nos dados"""
        if self.matches_df is None:
            return pd.DataFrame()
        
        all_teams = pd.concat([
            self.matches_df[["home_team_id", "home_team"]].rename(
                columns={"home_team_id": "id", "home_team": "name"}
            ),
            self.matches_df[["away_team_id", "away_team"]].rename(
                columns={"away_team_id": "id", "away_team": "name"}
            )
        ]).drop_duplicates().sort_values("name").reset_index(drop=True)
        
        return all_teams
    
    def _calculate_prediction_features(
        self, 
        home_team_id: int, 
        away_team_id: int
    ) -> pd.DataFrame:
        """
        Calcula features para uma partida hipotética.
        
        Usa a data atual como referência para calcular médias históricas.
        """
        # Usar data atual como referência (com timezone UTC para compatibilidade)
        current_date = pd.Timestamp.now(tz='UTC')
        
        # Stats do time da casa
        home_stats = self.engineer._calculate_team_stats(
            self.matches_df, home_team_id, current_date, is_home=True
        )
        
        # Stats do time visitante
        away_stats = self.engineer._calculate_team_stats(
            self.matches_df, away_team_id, current_date, is_home=False
        )
        
        # Stats gerais
        home_overall = self.engineer._calculate_overall_team_stats(
            self.matches_df, home_team_id, current_date
        )
        away_overall = self.engineer._calculate_overall_team_stats(
            self.matches_df, away_team_id, current_date
        )
        
        # Confronto direto
        h2h = self.engineer._calculate_h2h_stats(
            self.matches_df, home_team_id, away_team_id, current_date
        )
        
        # Montar DataFrame com features base
        base_features = {
            "home_avg_scored_home": home_stats["avg_goals_scored"],
            "home_avg_conceded_home": home_stats["avg_goals_conceded"],
            "home_cv_scored_home": home_stats["cv_goals_scored"],
            "home_cv_conceded_home": home_stats["cv_goals_conceded"],
            "home_cv_total_home": home_stats["cv_total_goals"],
            "away_avg_scored_away": away_stats["avg_goals_scored"],
            "away_avg_conceded_away": away_stats["avg_goals_conceded"],
            "away_cv_scored_away": away_stats["cv_goals_scored"],
            "away_cv_conceded_away": away_stats["cv_goals_conceded"],
            "away_cv_total_away": away_stats["cv_total_goals"],
            "home_overall_avg_scored": home_overall["overall_avg_scored"],
            "home_overall_avg_conceded": home_overall["overall_avg_conceded"],
            "home_overall_cv_total": home_overall["overall_cv_total"],
            "away_overall_avg_scored": away_overall["overall_avg_scored"],
            "away_overall_avg_conceded": away_overall["overall_avg_conceded"],
            "away_overall_cv_total": away_overall["overall_cv_total"],
            "h2h_avg_total_goals": h2h["h2h_avg_total_goals"] if not np.isnan(h2h["h2h_avg_total_goals"]) 
                                   else self.matches_df["total_goals"].mean()
        }
        
        features = pd.DataFrame([base_features])
        
        # Gerar features automaticas se o modelo precisar delas
        if self.model and self.model.feature_columns:
            features = self._generate_auto_features(features, base_features)
        
        return features
    
    def _generate_auto_features(
        self, 
        features_df: pd.DataFrame, 
        base_features: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Gera features automaticas baseado nas formulas salvas no modelo.
        
        Args:
            features_df: DataFrame com features base
            base_features: Dicionario com valores das features base
        
        Returns:
            DataFrame com features base + geradas
        """
        # Usar formulas do modelo primeiro, depois fallback para registry
        if hasattr(self.model, 'feature_formulas') and self.model.feature_formulas:
            registry_features = self.model.feature_formulas
        elif self.feature_registry and "features" in self.feature_registry:
            registry_features = self.feature_registry.get("features", {})
        else:
            return features_df
        
        needed_features = set(self.model.feature_columns) - set(features_df.columns)
        
        if not needed_features:
            return features_df
        
        generated = {}
        
        for feature_name in needed_features:
            if feature_name not in registry_features:
                # Feature nao encontrada no registry, usar 0
                generated[feature_name] = 0
                continue
            
            info = registry_features[feature_name]
            operands = info.get("operands", [])
            operation = info.get("operation", "")
            feature_type = info.get("type", "")
            
            try:
                if feature_type == "unary_transformation" and len(operands) == 1:
                    # Transformacao unaria
                    if operands[0] in base_features:
                        op_func = self.UNARY_OPS.get(operation)
                        if op_func:
                            val = base_features[operands[0]]
                            generated[feature_name] = op_func(val if not pd.isna(val) else 0)
                        else:
                            generated[feature_name] = 0
                    else:
                        generated[feature_name] = 0
                        
                elif feature_type in ["binary_combination", "interaction"] and len(operands) == 2:
                    # Combinacao binaria
                    if operands[0] in base_features and operands[1] in base_features:
                        op_func = self.BINARY_OPS.get(operation)
                        if op_func:
                            val1 = base_features[operands[0]]
                            val2 = base_features[operands[1]]
                            val1 = val1 if not pd.isna(val1) else 0
                            val2 = val2 if not pd.isna(val2) else 0
                            generated[feature_name] = op_func(val1, val2)
                        else:
                            generated[feature_name] = 0
                    else:
                        generated[feature_name] = 0
                        
                elif feature_type == "polynomial":
                    # Produto de multiplas features
                    result = 1.0
                    valid = True
                    for op in operands:
                        if op in base_features:
                            val = base_features[op]
                            result *= (val if not pd.isna(val) else 1)
                        else:
                            valid = False
                            break
                    generated[feature_name] = result if valid else 0
                else:
                    generated[feature_name] = 0
                    
            except Exception:
                generated[feature_name] = 0
        
        # Adicionar features geradas ao DataFrame
        for name, value in generated.items():
            features_df[name] = value
        
        return features_df
    
    def predict(
        self, 
        home_team: str, 
        away_team: str
    ) -> Optional[Dict[str, Any]]:
        """
        Faz predição de total de gols para uma partida.
        
        Args:
            home_team: Nome do time da casa
            away_team: Nome do time visitante
        
        Returns:
            Dicionário com predições e estatísticas
        """
        if self.model is None:
            print("Erro: Modelo não carregado.")
            return None
        
        if self.matches_df is None:
            print("Erro: Dados não carregados.")
            return None
        
        # Buscar times
        home = self.find_team(home_team)
        away = self.find_team(away_team)
        
        if home is None:
            print(f"Time não encontrado: {home_team}")
            print("Use 'python main.py teams' para listar times disponíveis.")
            return None
        
        if away is None:
            print(f"Time não encontrado: {away_team}")
            print("Use 'python main.py teams' para listar times disponíveis.")
            return None
        
        print(f"\n[PREDICAO] {home['name']} vs {away['name']}")
        print("-" * 50)
        
        # Calcular features
        features = self._calculate_prediction_features(home["id"], away["id"])
        
        # Garantir que apenas as features do modelo sejam usadas
        if self.model and self.model.feature_columns:
            # Verificar features faltantes
            missing = set(self.model.feature_columns) - set(features.columns)
            for col in missing:
                features[col] = 0  # Preencher faltantes com 0
            
            # Selecionar apenas as colunas do modelo na ordem correta
            features = features[self.model.feature_columns]
        
        # Verificar se há dados suficientes
        if features.isnull().any().any():
            print("Aviso: Dados insuficientes para alguns times.")
            features = features.fillna(self.matches_df["total_goals"].mean() / 2)
        
        # Fazer predição
        predicted_goals = self.model.predict(features)[0]
        
        # Calcular probabilidades para diferentes linhas
        over_probas = {}
        for threshold in [0.5, 1.5, 2.5, 3.5, 4.5]:
            proba = self.model.predict_proba_over(features, threshold)[0]
            over_probas[f"over_{threshold}"] = proba
        
        # Estatísticas históricas dos times
        home_matches = self.matches_df[
            self.matches_df["home_team_id"] == home["id"]
        ].tail(config.LOOKBACK_MATCHES)
        
        away_matches = self.matches_df[
            self.matches_df["away_team_id"] == away["id"]
        ].tail(config.LOOKBACK_MATCHES)
        
        result = {
            "home_team": home["name"],
            "away_team": away["name"],
            "predicted_total_goals": round(predicted_goals, 2),
            "over_probabilities": over_probas,
            "home_recent_stats": {
                "avg_scored": home_matches["home_goals"].mean() if len(home_matches) > 0 else None,
                "avg_conceded": home_matches["away_goals"].mean() if len(home_matches) > 0 else None,
                "n_matches": len(home_matches)
            },
            "away_recent_stats": {
                "avg_scored": away_matches["away_goals"].mean() if len(away_matches) > 0 else None,
                "avg_conceded": away_matches["home_goals"].mean() if len(away_matches) > 0 else None,
                "n_matches": len(away_matches)
            }
        }
        
        return result


def format_prediction(result: Dict[str, Any]) -> str:
    """Formata resultado da predição para exibição"""
    if result is None:
        return ""
    
    output = []
    output.append(f"\n{'='*50}")
    output.append(f"PREDICAO: {result['home_team']} vs {result['away_team']}")
    output.append(f"{'='*50}")
    
    output.append(f"\n>> Total de Gols Previsto: {result['predicted_total_goals']:.2f}")
    
    output.append(f"\n>> Probabilidades Over/Under:")
    for line, proba in result["over_probabilities"].items():
        under_proba = 1 - proba
        line_val = line.replace("over_", "")
        bar_over = "#" * int(proba * 20)
        bar_under = "#" * int(under_proba * 20)
        output.append(f"   Over {line_val}:  [{bar_over:20s}] {proba*100:.1f}%")
        output.append(f"   Under {line_val}: [{bar_under:20s}] {under_proba*100:.1f}%")
        output.append("")
    
    output.append(f">> Estatisticas Recentes ({config.LOOKBACK_MATCHES} jogos):")
    
    home_stats = result["home_recent_stats"]
    if home_stats["n_matches"] > 0:
        output.append(f"   {result['home_team']} (Casa):")
        output.append(f"      Media gols marcados: {home_stats['avg_scored']:.2f}")
        output.append(f"      Media gols sofridos: {home_stats['avg_conceded']:.2f}")
    
    away_stats = result["away_recent_stats"]
    if away_stats["n_matches"] > 0:
        output.append(f"   {result['away_team']} (Fora):")
        output.append(f"      Media gols marcados: {away_stats['avg_scored']:.2f}")
        output.append(f"      Media gols sofridos: {away_stats['avg_conceded']:.2f}")
    
    return "\n".join(output)


def main():
    """Função para teste do módulo"""
    predictor = MatchPredictor()
    
    if not predictor.load_data():
        return
    
    if not predictor.load_model():
        return
    
    # Exemplo de predição
    result = predictor.predict("Arsenal", "Chelsea")
    if result:
        print(format_prediction(result))


if __name__ == "__main__":
    main()

