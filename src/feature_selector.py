"""
Modulo para selecao automatica das melhores features.
Implementa 3 metodos: correlacao, feature importance e RFE.
"""
import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import config


class FeatureSelector:
    """Seleciona as melhores features usando diferentes metodos"""
    
    METHODS = ["correlation", "importance", "rfe", "mutual_info", "combined"]
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        self.selected_features = []
        self.feature_scores = {}
        self.selection_results = {}
    
    def _prepare_data(
        self, 
        df: pd.DataFrame, 
        target_col: str = "total_goals"
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepara dados para selecao de features"""
        
        # Excluir colunas nao-features
        exclude = ["match_id", "date", "home_team", "away_team", 
                   "home_team_id", "away_team_id", target_col, "h2h_n_matches"]
        
        feature_cols = [c for c in df.columns 
                       if c not in exclude and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]]
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Tratar NaN
        X = self.imputer.fit_transform(X)
        
        # Normalizar
        X = self.scaler.fit_transform(X)
        
        return X, y, feature_cols
    
    def select_by_correlation(
        self, 
        df: pd.DataFrame, 
        target_col: str = "total_goals",
        top_n: int = 20
    ) -> Dict[str, float]:
        """
        Seleciona features por correlacao com o target.
        
        Args:
            df: DataFrame com features
            target_col: Nome da coluna target
            top_n: Numero de features a selecionar
        
        Returns:
            Dicionario {feature: correlacao}
        """
        print("\n[SELECAO POR CORRELACAO]")
        
        exclude = ["match_id", "date", "home_team", "away_team", 
                   "home_team_id", "away_team_id", target_col, "h2h_n_matches"]
        
        feature_cols = [c for c in df.columns 
                       if c not in exclude and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]]
        
        correlations = {}
        for col in feature_cols:
            try:
                corr = df[col].corr(df[target_col])
                if not np.isnan(corr):
                    correlations[col] = abs(corr)  # Usar valor absoluto
            except Exception:
                continue
        
        # Ordenar por correlacao
        sorted_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        
        # Selecionar top N
        selected = dict(sorted_features[:top_n])
        
        print(f"Features avaliadas: {len(correlations)}")
        print(f"Top {top_n} selecionadas por correlacao")
        
        self.selection_results["correlation"] = {
            "method": "correlation",
            "all_scores": correlations,
            "selected": selected,
            "top_n": top_n
        }
        
        return selected
    
    def select_by_importance(
        self, 
        df: pd.DataFrame, 
        target_col: str = "total_goals",
        top_n: int = 20,
        n_estimators: int = 100
    ) -> Dict[str, float]:
        """
        Seleciona features por importancia do Random Forest.
        
        Args:
            df: DataFrame com features
            target_col: Nome da coluna target
            top_n: Numero de features a selecionar
            n_estimators: Numero de arvores do RF
        
        Returns:
            Dicionario {feature: importancia}
        """
        print("\n[SELECAO POR FEATURE IMPORTANCE]")
        
        X, y, feature_cols = self._prepare_data(df, target_col)
        
        # Treinar RF para obter importancias
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=10,
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )
        rf.fit(X, y)
        
        # Obter importancias
        importances = dict(zip(feature_cols, rf.feature_importances_))
        
        # Ordenar
        sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        
        # Selecionar top N
        selected = dict(sorted_features[:top_n])
        
        print(f"Features avaliadas: {len(importances)}")
        print(f"Top {top_n} selecionadas por importancia")
        
        self.selection_results["importance"] = {
            "method": "importance",
            "all_scores": importances,
            "selected": selected,
            "top_n": top_n
        }
        
        return selected
    
    def select_by_rfe(
        self, 
        df: pd.DataFrame, 
        target_col: str = "total_goals",
        top_n: int = 20,
        step: int = 5
    ) -> Dict[str, float]:
        """
        Seleciona features usando Recursive Feature Elimination.
        
        Args:
            df: DataFrame com features
            target_col: Nome da coluna target
            top_n: Numero de features a selecionar
            step: Numero de features a remover por iteracao
        
        Returns:
            Dicionario {feature: ranking}
        """
        print("\n[SELECAO POR RFE (Recursive Feature Elimination)]")
        print("Isso pode demorar alguns minutos...")
        
        X, y, feature_cols = self._prepare_data(df, target_col)
        
        # Modelo base para RFE
        estimator = RandomForestRegressor(
            n_estimators=50,
            max_depth=5,
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )
        
        # RFE
        rfe = RFE(
            estimator=estimator,
            n_features_to_select=top_n,
            step=step,
            verbose=0
        )
        rfe.fit(X, y)
        
        # Obter rankings (1 = melhor)
        rankings = dict(zip(feature_cols, rfe.ranking_))
        
        # Selecionar features com ranking 1
        selected = {f: 1.0 / r for f, r in rankings.items() if r <= top_n}
        
        # Ordenar por ranking
        selected = dict(sorted(selected.items(), key=lambda x: x[1], reverse=True))
        
        print(f"Features avaliadas: {len(rankings)}")
        print(f"Top {top_n} selecionadas por RFE")
        
        self.selection_results["rfe"] = {
            "method": "rfe",
            "all_scores": {f: 1.0/r for f, r in rankings.items()},
            "selected": selected,
            "top_n": top_n
        }
        
        return selected
    
    def select_by_mutual_info(
        self, 
        df: pd.DataFrame, 
        target_col: str = "total_goals",
        top_n: int = 20
    ) -> Dict[str, float]:
        """
        Seleciona features por informacao mutua com o target.
        
        Args:
            df: DataFrame com features
            target_col: Nome da coluna target
            top_n: Numero de features a selecionar
        
        Returns:
            Dicionario {feature: mutual_info}
        """
        print("\n[SELECAO POR MUTUAL INFORMATION]")
        
        X, y, feature_cols = self._prepare_data(df, target_col)
        
        # Calcular informacao mutua
        mi_scores = mutual_info_regression(X, y, random_state=config.RANDOM_STATE)
        
        # Criar dicionario
        mi_dict = dict(zip(feature_cols, mi_scores))
        
        # Ordenar
        sorted_features = sorted(mi_dict.items(), key=lambda x: x[1], reverse=True)
        
        # Selecionar top N
        selected = dict(sorted_features[:top_n])
        
        print(f"Features avaliadas: {len(mi_dict)}")
        print(f"Top {top_n} selecionadas por mutual information")
        
        self.selection_results["mutual_info"] = {
            "method": "mutual_info",
            "all_scores": mi_dict,
            "selected": selected,
            "top_n": top_n
        }
        
        return selected
    
    def select_combined(
        self, 
        df: pd.DataFrame, 
        target_col: str = "total_goals",
        top_n: int = 20,
        methods: List[str] = None
    ) -> Dict[str, float]:
        """
        Seleciona features combinando multiplos metodos.
        
        Usa votacao ponderada: features que aparecem em mais metodos
        recebem maior pontuacao.
        
        Args:
            df: DataFrame com features
            target_col: Nome da coluna target
            top_n: Numero de features a selecionar
            methods: Lista de metodos a usar (default: todos)
        
        Returns:
            Dicionario {feature: score_combinado}
        """
        methods = methods or ["correlation", "importance", "mutual_info"]
        
        print(f"\n[SELECAO COMBINADA: {', '.join(methods)}]")
        
        # Executar cada metodo
        all_selections = {}
        for method in methods:
            if method == "correlation":
                all_selections[method] = self.select_by_correlation(df, target_col, top_n * 2)
            elif method == "importance":
                all_selections[method] = self.select_by_importance(df, target_col, top_n * 2)
            elif method == "rfe":
                all_selections[method] = self.select_by_rfe(df, target_col, top_n * 2)
            elif method == "mutual_info":
                all_selections[method] = self.select_by_mutual_info(df, target_col, top_n * 2)
        
        # Combinar scores (normalizar cada metodo para 0-1)
        combined_scores = {}
        
        for method, selections in all_selections.items():
            if not selections:
                continue
                
            max_score = max(selections.values()) if selections.values() else 1
            min_score = min(selections.values()) if selections.values() else 0
            
            for feature, score in selections.items():
                # Normalizar score
                if max_score > min_score:
                    normalized = (score - min_score) / (max_score - min_score)
                else:
                    normalized = 1.0
                
                if feature not in combined_scores:
                    combined_scores[feature] = 0
                
                combined_scores[feature] += normalized
        
        # Ordenar por score combinado
        sorted_features = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Selecionar top N
        selected = dict(sorted_features[:top_n])
        
        print(f"\n{'='*60}")
        print(f"RESULTADO DA SELECAO COMBINADA")
        print(f"{'='*60}")
        print(f"Features avaliadas: {len(combined_scores)}")
        print(f"Top {top_n} selecionadas")
        
        self.selection_results["combined"] = {
            "method": "combined",
            "methods_used": methods,
            "all_scores": combined_scores,
            "selected": selected,
            "top_n": top_n
        }
        
        return selected
    
    def select_features(
        self, 
        df: pd.DataFrame, 
        method: str = "importance",
        target_col: str = "total_goals",
        top_n: int = 20
    ) -> Dict[str, float]:
        """
        Metodo principal para selecao de features.
        
        Args:
            df: DataFrame com features
            method: Metodo de selecao ('correlation', 'importance', 'rfe', 'mutual_info', 'combined')
            target_col: Nome da coluna target
            top_n: Numero de features a selecionar
        
        Returns:
            Dicionario {feature: score}
        """
        if method not in self.METHODS:
            raise ValueError(f"Metodo invalido: {method}. Use: {self.METHODS}")
        
        if method == "correlation":
            selected = self.select_by_correlation(df, target_col, top_n)
        elif method == "importance":
            selected = self.select_by_importance(df, target_col, top_n)
        elif method == "rfe":
            selected = self.select_by_rfe(df, target_col, top_n)
        elif method == "mutual_info":
            selected = self.select_by_mutual_info(df, target_col, top_n)
        elif method == "combined":
            selected = self.select_combined(df, target_col, top_n)
        
        self.selected_features = list(selected.keys())
        self.feature_scores = selected
        
        return selected
    
    def print_selected_features(self, selected: Dict[str, float] = None):
        """Imprime features selecionadas de forma formatada"""
        selected = selected or self.feature_scores
        
        print(f"\n{'='*60}")
        print(f"FEATURES SELECIONADAS ({len(selected)})")
        print(f"{'='*60}")
        
        for i, (feature, score) in enumerate(selected.items(), 1):
            bar = "#" * int(score * 20) if score <= 1 else "#" * int(min(score, 20))
            print(f"{i:2d}. {feature:40s} [{bar:20s}] {score:.4f}")
    
    def get_selected_dataframe(
        self, 
        df: pd.DataFrame, 
        include_target: bool = True,
        include_ids: bool = True
    ) -> pd.DataFrame:
        """
        Retorna DataFrame apenas com features selecionadas.
        
        Args:
            df: DataFrame original
            include_target: Se True, inclui coluna target
            include_ids: Se True, inclui colunas de identificacao
        
        Returns:
            DataFrame filtrado
        """
        cols = list(self.selected_features)
        
        if include_target and "total_goals" in df.columns:
            cols.append("total_goals")
        
        if include_ids:
            id_cols = ["match_id", "date", "home_team", "away_team", 
                      "home_team_id", "away_team_id"]
            cols = [c for c in id_cols if c in df.columns] + cols
        
        return df[cols].copy()
    
    def update_registry(self, registry: Dict, method: str = None) -> Dict:
        """Atualiza o registry JSON com informacoes de selecao"""
        method = method or list(self.selection_results.keys())[-1]
        
        registry["selection"] = {
            "method": method,
            "selected_features": self.selected_features,
            "scores": self.feature_scores,
            "results": self.selection_results.get(method, {})
        }
        
        return registry
    
    def save_selected_features(
        self, 
        df: pd.DataFrame, 
        filepath: Optional[str] = None
    ):
        """Salva DataFrame com features selecionadas"""
        filepath = filepath or os.path.join(config.DATA_DIR, "selected_features.csv")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        selected_df = self.get_selected_dataframe(df)
        selected_df.to_csv(filepath, index=False)
        
        print(f"Features selecionadas salvas em: {filepath}")


def main():
    """Funcao para teste do modulo"""
    from feature_generator import FeatureGenerator
    
    # Carregar features geradas
    generator = FeatureGenerator()
    
    try:
        df = generator.load_features()
        registry = generator.load_registry()
    except FileNotFoundError:
        print("Erro: Execute primeiro 'python main.py generate'")
        return
    
    # Selecionar features
    selector = FeatureSelector()
    
    # Testar metodo combinado
    selected = selector.select_features(df, method="combined", top_n=20)
    selector.print_selected_features(selected)
    
    # Salvar
    selector.save_selected_features(df)
    
    # Atualizar registry
    updated_registry = selector.update_registry(registry)
    
    with open(os.path.join(config.DATA_DIR, "features_registry.json"), "w") as f:
        json.dump(updated_registry, f, indent=2)


if __name__ == "__main__":
    main()

