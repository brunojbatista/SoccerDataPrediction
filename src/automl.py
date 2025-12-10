"""
Modulo AutoML para otimizacao automatica de features e modelo.
Busca a melhor combinacao de features + hiperparametros maximizando R2 do teste.
"""
import os
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import config
from src.feature_generator import FeatureGenerator
from src.feature_selector import FeatureSelector


class AutoMLOptimizer:
    """
    Sistema AutoML que automaticamente:
    1. Gera features aleatorias
    2. Seleciona as melhores
    3. Otimiza hiperparametros
    4. Salva a melhor combinacao baseado no R2 do teste
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        
        # Melhor resultado encontrado
        self.best_r2 = float('-inf')
        self.best_mae = float('inf')
        self.best_model = None
        self.best_config = None
        self.best_features = None
        self.best_feature_registry = None
        self.best_iteration = 0
        
        # Historico de todas as iteracoes
        self.iterations_history = []
        
        # Configuracoes de modelos a testar (reduzido para velocidade)
        self.model_configs = self._get_model_configs()
    
    def _get_model_configs(self) -> List[Dict]:
        """Retorna configuracoes de modelos otimizadas para velocidade"""
        configs = []
        
        # RandomForest - configs mais promissoras
        for n_est in [50, 100]:
            for max_depth in [3, 5, 7]:
                for min_leaf in [5, 10, 20]:
                    configs.append({
                        "name": "RandomForest",
                        "class": RandomForestRegressor,
                        "params": {
                            "n_estimators": n_est,
                            "max_depth": max_depth,
                            "min_samples_leaf": min_leaf,
                            "random_state": config.RANDOM_STATE,
                            "n_jobs": -1
                        }
                    })
        
        # GradientBoosting
        for n_est in [50, 100]:
            for max_depth in [2, 3, 4]:
                for lr in [0.01, 0.05, 0.1]:
                    configs.append({
                        "name": "GradientBoosting",
                        "class": GradientBoostingRegressor,
                        "params": {
                            "n_estimators": n_est,
                            "max_depth": max_depth,
                            "learning_rate": lr,
                            "min_samples_leaf": 5,
                            "random_state": config.RANDOM_STATE
                        }
                    })
        
        # HistGradientBoosting (aceita NaN)
        for max_depth in [3, 5, 7]:
            for lr in [0.01, 0.05, 0.1]:
                configs.append({
                    "name": "HistGradientBoosting",
                    "class": HistGradientBoostingRegressor,
                    "params": {
                        "max_iter": 100,
                        "max_depth": max_depth,
                        "learning_rate": lr,
                        "random_state": config.RANDOM_STATE
                    }
                })
        
        # Ridge e Lasso
        for alpha in [0.1, 1.0, 10.0, 100.0]:
            configs.append({
                "name": "Ridge",
                "class": Ridge,
                "params": {"alpha": alpha, "random_state": config.RANDOM_STATE}
            })
        
        for alpha in [0.01, 0.1, 1.0]:
            configs.append({
                "name": "Lasso",
                "class": Lasso,
                "params": {"alpha": alpha, "random_state": config.RANDOM_STATE, "max_iter": 10000}
            })
        
        return configs
    
    def _evaluate_model(
        self,
        model,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Treina e avalia um modelo"""
        try:
            model.fit(X_train, y_train)
            
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            return {
                "train_mae": mean_absolute_error(y_train, y_pred_train),
                "train_r2": r2_score(y_train, y_pred_train),
                "test_mae": mean_absolute_error(y_test, y_pred_test),
                "test_r2": r2_score(y_test, y_pred_test),
                "success": True
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _run_iteration(
        self,
        base_features_df: pd.DataFrame,
        iteration: int,
        generate_count: int,
        n_features_to_select: int,
        selection_method: str,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Executa uma iteracao do AutoML.
        
        Args:
            base_features_df: DataFrame com features base
            iteration: Numero da iteracao
            generate_count: Quantidade de features a gerar
            n_features_to_select: Quantidade de features a selecionar
            selection_method: Metodo de selecao
            verbose: Se True, mostra progresso
        
        Returns:
            Dicionario com resultados da iteracao
        """
        seed = random.randint(1, 100000)
        
        if verbose:
            print(f"\n--- Iteracao {iteration} (seed={seed}, features={n_features_to_select}) ---")
        
        # 1. Gerar features
        generator = FeatureGenerator(random_seed=seed)
        generated_df = generator.generate_features(base_features_df, count=generate_count, verbose=False)
        
        # 2. Selecionar features
        selector = FeatureSelector()
        selected = selector.select_features(
            generated_df, 
            method=selection_method, 
            top_n=n_features_to_select
        )
        
        selected_features = list(selected.keys())
        
        if not selected_features:
            return {"success": False, "error": "Nenhuma feature selecionada"}
        
        # 3. Preparar dados
        X = generated_df[selected_features].copy()
        y = generated_df["total_goals"].copy()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=config.RANDOM_STATE
        )
        
        # Criar novos imputer/scaler para esta iteracao
        iter_imputer = SimpleImputer(strategy='mean')
        iter_scaler = StandardScaler()
        
        # Tratar NaN e normalizar
        X_train_imp = iter_imputer.fit_transform(X_train)
        X_test_imp = iter_imputer.transform(X_test)
        
        X_train_scaled = iter_scaler.fit_transform(X_train_imp)
        X_test_scaled = iter_scaler.transform(X_test_imp)
        
        # 4. Testar modelos
        best_iter_r2 = float('-inf')
        best_iter_model = None
        best_iter_config = None
        best_iter_metrics = None
        
        for model_cfg in self.model_configs:
            try:
                model = model_cfg["class"](**model_cfg["params"])
                metrics = self._evaluate_model(
                    model, X_train_scaled, X_test_scaled, y_train, y_test
                )
                
                if metrics["success"] and metrics["test_r2"] > best_iter_r2:
                    best_iter_r2 = metrics["test_r2"]
                    best_iter_model = model
                    best_iter_config = model_cfg
                    best_iter_metrics = metrics
                    
            except Exception:
                continue
        
        if best_iter_model is None:
            return {"success": False, "error": "Nenhum modelo convergiu"}
        
        if verbose:
            print(f"    Melhor: {best_iter_config['name']} | R2={best_iter_r2:.4f} | MAE={best_iter_metrics['test_mae']:.4f}")
        
        # Verificar se eh o melhor global
        is_best = best_iter_r2 > self.best_r2
        
        if is_best:
            self.best_r2 = best_iter_r2
            self.best_mae = best_iter_metrics["test_mae"]
            self.best_model = best_iter_model
            self.best_config = {
                "seed": seed,
                "features_generated": generate_count,
                "features_selected": n_features_to_select,
                "selection_method": selection_method,
                "model_type": best_iter_config["name"],
                "model_params": best_iter_config["params"]
            }
            self.best_features = selected_features
            self.best_feature_registry = generator.registry
            self.best_iteration = iteration
            self.best_scaler = iter_scaler
            self.best_imputer = iter_imputer
            
            if verbose:
                print(f"    *** NOVO MELHOR R2: {best_iter_r2:.4f} ***")
        
        result = {
            "success": True,
            "iteration": iteration,
            "seed": seed,
            "n_features": n_features_to_select,
            "model_type": best_iter_config["name"],
            "test_r2": best_iter_r2,
            "test_mae": best_iter_metrics["test_mae"],
            "train_r2": best_iter_metrics["train_r2"],
            "is_best": is_best
        }
        
        self.iterations_history.append(result)
        
        return result
    
    def run(
        self,
        base_features_df: pd.DataFrame,
        iterations: int = 10,
        min_features: int = 10,
        max_features: int = 50,
        generate_count: int = 200,
        selection_method: str = "importance",
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Executa o pipeline AutoML completo.
        
        Args:
            base_features_df: DataFrame com features base
            iterations: Numero de iteracoes
            min_features: Minimo de features a selecionar
            max_features: Maximo de features a selecionar
            generate_count: Features a gerar por iteracao
            selection_method: Metodo de selecao
            verbose: Se True, mostra progresso
        
        Returns:
            Dicionario com resultados do AutoML
        """
        start_time = datetime.now()
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"AUTOML - OTIMIZACAO AUTOMATICA")
            print(f"{'='*60}")
            print(f"Iteracoes: {iterations}")
            print(f"Features a gerar: {generate_count}")
            print(f"Features a selecionar: {min_features} - {max_features}")
            print(f"Metodo de selecao: {selection_method}")
            print(f"Modelos a testar: {len(self.model_configs)}")
            print(f"{'='*60}")
        
        # Executar iteracoes
        for i in range(1, iterations + 1):
            # Variar numero de features selecionadas
            n_features = random.randint(min_features, max_features)
            
            result = self._run_iteration(
                base_features_df=base_features_df,
                iteration=i,
                generate_count=generate_count,
                n_features_to_select=n_features,
                selection_method=selection_method,
                verbose=verbose
            )
            
            if not result["success"]:
                if verbose:
                    print(f"    Erro: {result.get('error', 'Desconhecido')}")
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        # Resumo final
        if verbose:
            print(f"\n{'='*60}")
            print(f"AUTOML COMPLETO")
            print(f"{'='*60}")
            print(f"Duracao: {duration:.1f} segundos")
            print(f"Iteracoes executadas: {len(self.iterations_history)}")
            print(f"\nMELHOR RESULTADO (Iteracao {self.best_iteration}):")
            print(f"  R2 Teste: {self.best_r2:.4f}")
            print(f"  MAE Teste: {self.best_mae:.4f}")
            print(f"  Modelo: {self.best_config['model_type']}")
            print(f"  Features: {self.best_config['features_selected']}")
            print(f"  Seed: {self.best_config['seed']}")
        
        return {
            "best_r2": self.best_r2,
            "best_mae": self.best_mae,
            "best_config": self.best_config,
            "best_features": self.best_features,
            "iterations": len(self.iterations_history),
            "duration_seconds": duration
        }
    
    def save_best_model(self, filepath: Optional[str] = None):
        """Salva o melhor modelo encontrado"""
        if self.best_model is None:
            raise ValueError("Nenhum modelo foi otimizado ainda.")
        
        filepath = filepath or config.MODEL_FILE
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        import joblib
        
        # Extrair formulas das features usadas
        features_formulas = {}
        if self.best_feature_registry and "features" in self.best_feature_registry:
            for f in self.best_features:
                if f in self.best_feature_registry["features"]:
                    features_formulas[f] = self.best_feature_registry["features"][f]
        
        model_data = {
            "model": self.best_model,
            "scaler": self.best_scaler,
            "imputer": self.best_imputer,
            "feature_columns": self.best_features,
            "feature_formulas": features_formulas,  # Formulas para reconstruir features
            "model_type": self.best_config["model_type"].lower().replace(" ", "_"),
            "is_trained": True,
            "automl_config": self.best_config,
            "automl_r2": self.best_r2,
            "automl_mae": self.best_mae
        }
        
        joblib.dump(model_data, filepath)
        print(f"\nModelo salvo em: {filepath}")
    
    def save_report(self, filepath: Optional[str] = None):
        """Salva relatorio completo do AutoML"""
        filepath = filepath or os.path.join(config.MODELS_DIR, "automl_report.json")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Preparar features usadas com formulas
        features_used = {}
        if self.best_feature_registry and "features" in self.best_feature_registry:
            for f in self.best_features:
                if f in self.best_feature_registry["features"]:
                    info = self.best_feature_registry["features"][f]
                    features_used[f] = {
                        "formula": info.get("formula", f),
                        "type": info.get("type", "base"),
                        "operands": info.get("operands", [])
                    }
                else:
                    features_used[f] = {"formula": f, "type": "base"}
        
        report = {
            "automl_run": {
                "completed_at": datetime.now().isoformat(),
                "total_iterations": len(self.iterations_history),
                "best_iteration": self.best_iteration,
                "best_r2_test": self.best_r2,
                "best_mae_test": self.best_mae
            },
            "best_config": self.best_config,
            "features_used": features_used,
            "all_iterations": self.iterations_history
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"Relatorio salvo em: {filepath}")
    
    def save_feature_registry(self, filepath: Optional[str] = None):
        """Salva registry das features usadas"""
        filepath = filepath or os.path.join(config.DATA_DIR, "features_registry.json")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        if self.best_feature_registry:
            # Adicionar info de selecao
            self.best_feature_registry["automl"] = {
                "selected_features": self.best_features,
                "best_r2": self.best_r2,
                "best_config": self.best_config
            }
            
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(self.best_feature_registry, f, indent=2, ensure_ascii=False)
            
            print(f"Registry salvo em: {filepath}")


def main():
    """Funcao para teste do modulo"""
    from feature_engineering import FeatureEngineer
    
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Execute primeiro 'python main.py features'")
        return
    
    print(f"Features base carregadas: {len(features_df)} partidas")
    
    # Executar AutoML
    automl = AutoMLOptimizer()
    results = automl.run(
        base_features_df=features_df,
        iterations=5,
        min_features=10,
        max_features=30,
        generate_count=100,
        verbose=True
    )
    
    # Salvar
    automl.save_best_model()
    automl.save_report()
    automl.save_feature_registry()


if __name__ == "__main__":
    main()

