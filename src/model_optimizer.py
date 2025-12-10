"""
Modulo para otimizacao de hiperparametros do modelo.
Testa multiplas configuracoes e salva o melhor modelo.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import config


class ModelOptimizer:
    """Otimiza hiperparametros e encontra o melhor modelo"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')  # Preenche NaN com media
        self.results = []
        self.best_model = None
        self.best_score = float('inf')  # Menor MAE = melhor
        self.best_config = None
        self.feature_columns = None
    
    def get_model_configs(self) -> List[Dict[str, Any]]:
        """
        Retorna lista de configuracoes de modelos para testar.
        """
        configs = []
        
        # Random Forest - varias configuracoes
        for n_estimators in [50, 100, 200]:
            for max_depth in [3, 5, 7, 10, None]:
                for min_samples_leaf in [2, 5, 10, 20]:
                    configs.append({
                        "name": "RandomForest",
                        "model_class": RandomForestRegressor,
                        "params": {
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "min_samples_leaf": min_samples_leaf,
                            "min_samples_split": 5,
                            "random_state": config.RANDOM_STATE,
                            "n_jobs": -1
                        }
                    })
        
        # Gradient Boosting - varias configuracoes
        for n_estimators in [50, 100, 200]:
            for max_depth in [2, 3, 4, 5]:
                for learning_rate in [0.01, 0.05, 0.1]:
                    configs.append({
                        "name": "GradientBoosting",
                        "model_class": GradientBoostingRegressor,
                        "params": {
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "learning_rate": learning_rate,
                            "min_samples_leaf": 5,
                            "min_samples_split": 5,
                            "random_state": config.RANDOM_STATE
                        }
                    })
        
        # HistGradientBoosting (aceita NaN nativamente, geralmente melhor)
        for max_iter in [100, 200, 300]:
            for max_depth in [3, 5, 7, 10]:
                for learning_rate in [0.01, 0.05, 0.1]:
                    configs.append({
                        "name": "HistGradientBoosting",
                        "model_class": HistGradientBoostingRegressor,
                        "params": {
                            "max_iter": max_iter,
                            "max_depth": max_depth,
                            "learning_rate": learning_rate,
                            "min_samples_leaf": 10,
                            "random_state": config.RANDOM_STATE
                        }
                    })
        
        # Ridge Regression (modelo linear regularizado)
        for alpha in [0.1, 1.0, 10.0, 100.0]:
            configs.append({
                "name": "Ridge",
                "model_class": Ridge,
                "params": {
                    "alpha": alpha,
                    "random_state": config.RANDOM_STATE
                }
            })
        
        # Lasso Regression
        for alpha in [0.01, 0.1, 1.0]:
            configs.append({
                "name": "Lasso",
                "model_class": Lasso,
                "params": {
                    "alpha": alpha,
                    "random_state": config.RANDOM_STATE,
                    "max_iter": 10000
                }
            })
        
        return configs
    
    def evaluate_model(
        self, 
        model, 
        X_train: np.ndarray, 
        X_test: np.ndarray, 
        y_train: pd.Series, 
        y_test: pd.Series
    ) -> Dict[str, float]:
        """Treina e avalia um modelo"""
        
        # Treinar
        model.fit(X_train, y_train)
        
        # Predizer
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calcular metricas
        metrics = {
            "train_mae": mean_absolute_error(y_train, y_pred_train),
            "train_rmse": np.sqrt(mean_squared_error(y_train, y_pred_train)),
            "train_r2": r2_score(y_train, y_pred_train),
            "test_mae": mean_absolute_error(y_test, y_pred_test),
            "test_rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
            "test_r2": r2_score(y_test, y_pred_test),
            # Diferenca entre treino e teste (para detectar overfitting)
            "overfit_gap": mean_absolute_error(y_train, y_pred_train) - mean_absolute_error(y_test, y_pred_test)
        }
        
        return metrics
    
    def optimize(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        test_size: float = 0.2,
        top_n: int = 10,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Executa otimizacao testando todas as configuracoes.
        
        Args:
            X: Features
            y: Target
            test_size: Proporcao de dados para teste
            top_n: Numero de melhores modelos para mostrar
            verbose: Se True, mostra progresso
        
        Returns:
            Dicionario com resultados da otimizacao
        """
        self.feature_columns = list(X.columns)
        
        # Split dos dados
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=config.RANDOM_STATE
        )
        
        # Preencher valores NaN com a media
        X_train_imputed = self.imputer.fit_transform(X_train)
        X_test_imputed = self.imputer.transform(X_test)
        
        # Normalizar
        X_train_scaled = self.scaler.fit_transform(X_train_imputed)
        X_test_scaled = self.scaler.transform(X_test_imputed)
        
        configs = self.get_model_configs()
        total_configs = len(configs)
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"OTIMIZACAO DE HIPERPARAMETROS")
            print(f"{'='*60}")
            print(f"Total de configuracoes a testar: {total_configs}")
            print(f"Amostras de treino: {len(X_train)}")
            print(f"Amostras de teste: {len(X_test)}")
            print(f"{'='*60}\n")
        
        self.results = []
        
        for i, cfg in enumerate(configs):
            try:
                # Criar modelo
                model = cfg["model_class"](**cfg["params"])
                
                # Avaliar
                metrics = self.evaluate_model(
                    model, X_train_scaled, X_test_scaled, y_train, y_test
                )
                
                # Guardar resultado
                result = {
                    "config": cfg,
                    "metrics": metrics,
                    "model": model
                }
                self.results.append(result)
                
                # Verificar se eh o melhor (menor MAE no teste)
                if metrics["test_mae"] < self.best_score:
                    self.best_score = metrics["test_mae"]
                    self.best_model = model
                    self.best_config = cfg
                
                if verbose and (i + 1) % 20 == 0:
                    print(f"Progresso: {i+1}/{total_configs} configuracoes testadas...")
                    print(f"  Melhor MAE ate agora: {self.best_score:.4f}")
            
            except Exception as e:
                if verbose:
                    print(f"Erro na config {i+1}: {e}")
        
        # Ordenar resultados por MAE do teste
        self.results.sort(key=lambda x: x["metrics"]["test_mae"])
        
        if verbose:
            self._print_results(top_n)
        
        return {
            "best_config": self.best_config,
            "best_score": self.best_score,
            "total_tested": len(self.results),
            "top_results": self.results[:top_n]
        }
    
    def _print_results(self, top_n: int = 10):
        """Imprime os melhores resultados"""
        print(f"\n{'='*60}")
        print(f"TOP {top_n} MELHORES MODELOS")
        print(f"{'='*60}\n")
        
        for i, result in enumerate(self.results[:top_n]):
            cfg = result["config"]
            metrics = result["metrics"]
            
            print(f"{i+1}. {cfg['name']}")
            print(f"   Parametros: {self._format_params(cfg['params'])}")
            print(f"   [TREINO] MAE: {metrics['train_mae']:.3f} | R2: {metrics['train_r2']:.3f}")
            print(f"   [TESTE]  MAE: {metrics['test_mae']:.3f} | R2: {metrics['test_r2']:.3f}")
            print(f"   Overfit Gap: {abs(metrics['overfit_gap']):.3f}")
            print()
        
        # Melhor modelo
        print(f"{'='*60}")
        print(f"MELHOR MODELO ENCONTRADO")
        print(f"{'='*60}")
        best = self.results[0]
        cfg = best["config"]
        metrics = best["metrics"]
        
        print(f"\nModelo: {cfg['name']}")
        print(f"Parametros: {json.dumps(cfg['params'], indent=2, default=str)}")
        print(f"\nMetricas:")
        print(f"   [TREINO] MAE: {metrics['train_mae']:.4f} | RMSE: {metrics['train_rmse']:.4f} | R2: {metrics['train_r2']:.4f}")
        print(f"   [TESTE]  MAE: {metrics['test_mae']:.4f} | RMSE: {metrics['test_rmse']:.4f} | R2: {metrics['test_r2']:.4f}")
    
    def _format_params(self, params: dict) -> str:
        """Formata parametros para exibicao compacta"""
        # Filtrar parametros menos importantes
        skip = ["random_state", "n_jobs", "max_iter"]
        formatted = {k: v for k, v in params.items() if k not in skip}
        return str(formatted).replace("'", "")
    
    def save_best_model(self, filepath: Optional[str] = None):
        """Salva o melhor modelo encontrado"""
        if self.best_model is None:
            raise ValueError("Nenhum modelo foi otimizado ainda. Execute optimize() primeiro.")
        
        filepath = filepath or config.MODEL_FILE
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Determinar tipo do modelo
        model_type = self.best_config["name"].lower().replace(" ", "_")
        
        model_data = {
            "model": self.best_model,
            "scaler": self.scaler,
            "imputer": self.imputer,
            "feature_columns": self.feature_columns,
            "model_type": model_type,
            "is_trained": True,
            "config": self.best_config,
            "best_score": self.best_score,
            "optimization_date": datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        print(f"\nMelhor modelo salvo em: {filepath}")
        print(f"   Tipo: {self.best_config['name']}")
        print(f"   MAE no teste: {self.best_score:.4f}")
    
    def save_results_report(self, filepath: Optional[str] = None):
        """Salva relatorio completo dos resultados"""
        filepath = filepath or os.path.join(config.MODELS_DIR, "optimization_report.json")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        report = {
            "optimization_date": datetime.now().isoformat(),
            "total_configs_tested": len(self.results),
            "best_model": {
                "name": self.best_config["name"],
                "params": {k: str(v) for k, v in self.best_config["params"].items()},
                "test_mae": self.best_score
            },
            "top_10_results": [
                {
                    "rank": i + 1,
                    "name": r["config"]["name"],
                    "params": {k: str(v) for k, v in r["config"]["params"].items()},
                    "test_mae": r["metrics"]["test_mae"],
                    "test_r2": r["metrics"]["test_r2"],
                    "train_mae": r["metrics"]["train_mae"],
                    "overfit_gap": abs(r["metrics"]["overfit_gap"])
                }
                for i, r in enumerate(self.results[:10])
            ]
        }
        
        with open(filepath, "w") as f:
            json.dump(report, f, indent=2)
        
        print(f"Relatorio salvo em: {filepath}")


def main():
    """Funcao principal para teste"""
    from feature_engineering import FeatureEngineer
    
    # Carregar features
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Features nao encontradas.")
        print("Execute primeiro: python main.py features")
        return
    
    # Preparar dados
    X, y = engineer.prepare_training_data(features_df)
    
    print(f"Dataset: {len(X)} partidas")
    print(f"Features: {len(X.columns)}")
    
    # Otimizar
    optimizer = ModelOptimizer()
    results = optimizer.optimize(X, y, verbose=True)
    
    # Salvar melhor modelo
    optimizer.save_best_model()
    optimizer.save_results_report()


if __name__ == "__main__":
    main()

