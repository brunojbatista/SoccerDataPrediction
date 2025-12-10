"""
Módulo para treinamento do modelo de Machine Learning.
"""
import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import config


class GoalsPredictor:
    """Modelo de ML para prever total de gols em partidas de futebol"""
    
    def __init__(self, model_type: str = "random_forest"):
        """
        Inicializa o modelo.
        
        Args:
            model_type: Tipo de modelo ('random_forest' ou 'gradient_boosting')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        self.feature_columns = None
        self.is_trained = False
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Inicializa o modelo baseado no tipo escolhido"""
        if self.model_type == "random_forest":
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=config.RANDOM_STATE,
                n_jobs=-1
            )
        elif self.model_type == "gradient_boosting":
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=config.RANDOM_STATE
            )
        else:
            raise ValueError(f"Tipo de modelo desconhecido: {self.model_type}")
    
    def train(
        self, 
        X: pd.DataFrame, 
        y: pd.Series,
        test_size: float = None
    ) -> Dict[str, Any]:
        """
        Treina o modelo com os dados fornecidos.
        
        Args:
            X: DataFrame com features
            y: Series com target (total de gols)
            test_size: Proporção de dados para teste
        
        Returns:
            Dicionário com métricas de avaliação
        """
        test_size = test_size or config.TEST_SIZE
        self.feature_columns = list(X.columns)
        
        print(f"Treinando modelo {self.model_type}...")
        print(f"Total de amostras: {len(X)}")
        print(f"Features utilizadas: {len(self.feature_columns)}")
        
        # Split dos dados
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=config.RANDOM_STATE
        )
        
        print(f"Amostras de treino: {len(X_train)}")
        print(f"Amostras de teste: {len(X_test)}")
        
        # Normalizar features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Treinar modelo
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Fazer predições
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        # Calcular métricas
        metrics = {
            "train": {
                "mae": mean_absolute_error(y_train, y_pred_train),
                "rmse": np.sqrt(mean_squared_error(y_train, y_pred_train)),
                "r2": r2_score(y_train, y_pred_train)
            },
            "test": {
                "mae": mean_absolute_error(y_test, y_pred_test),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
                "r2": r2_score(y_test, y_pred_test)
            }
        }
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, 
            self.scaler.transform(X), 
            y, 
            cv=5, 
            scoring="neg_mean_absolute_error"
        )
        metrics["cv_mae"] = -cv_scores.mean()
        metrics["cv_mae_std"] = cv_scores.std()
        
        # Feature importance (para modelos baseados em árvore)
        if hasattr(self.model, "feature_importances_"):
            importance = pd.DataFrame({
                "feature": self.feature_columns,
                "importance": self.model.feature_importances_
            }).sort_values("importance", ascending=False)
            metrics["feature_importance"] = importance
        
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Faz predições para novas partidas.
        
        Args:
            X: DataFrame com features das partidas
        
        Returns:
            Array com predições de total de gols
        """
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado. Execute train() primeiro.")
        
        # Garantir que as colunas estão na ordem correta
        X = X[self.feature_columns]
        
        # Aplicar imputer se disponivel
        if self.imputer is not None:
            X_imputed = self.imputer.transform(X)
        else:
            X_imputed = X
        
        X_scaled = self.scaler.transform(X_imputed)
        
        return self.model.predict(X_scaled)
    
    def predict_proba_over(self, X: pd.DataFrame, threshold: float = 2.5) -> np.ndarray:
        """
        Calcula probabilidade estimada de over (mais gols que threshold).
        
        Para Random Forest, usa a distribuição das árvores.
        Para outros modelos, usa aproximação normal.
        
        Args:
            X: DataFrame com features
            threshold: Limiar de gols (ex: 2.5 para over 2.5)
        
        Returns:
            Array com probabilidades estimadas
        """
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado.")
        
        X = X[self.feature_columns]
        
        # Aplicar imputer se disponivel
        if self.imputer is not None:
            X_imputed = self.imputer.transform(X)
        else:
            X_imputed = X
        
        X_scaled = self.scaler.transform(X_imputed)
        
        if self.model_type == "random_forest":
            # Para RF, calcular predição de cada árvore
            predictions = np.array([
                tree.predict(X_scaled) 
                for tree in self.model.estimators_
            ])
            # Proporção de árvores que preveem > threshold
            proba = (predictions > threshold).mean(axis=0)
        else:
            # Aproximação usando predição média e erro histórico
            pred = self.model.predict(X_scaled)
            # Usar aproximação simples
            proba = np.where(pred > threshold, 0.6 + (pred - threshold) * 0.1, 
                           0.4 - (threshold - pred) * 0.1)
            proba = np.clip(proba, 0.1, 0.9)
        
        return proba
    
    def save(self, filepath: Optional[str] = None):
        """Salva modelo treinado em arquivo"""
        filepath = filepath or config.MODEL_FILE
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "imputer": self.imputer,
            "feature_columns": self.feature_columns,
            "model_type": self.model_type,
            "is_trained": self.is_trained
        }
        
        joblib.dump(model_data, filepath)
        print(f"Modelo salvo em {filepath}")
    
    @classmethod
    def load(cls, filepath: Optional[str] = None) -> "GoalsPredictor":
        """Carrega modelo de arquivo"""
        filepath = filepath or config.MODEL_FILE
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Modelo não encontrado: {filepath}")
        
        model_data = joblib.load(filepath)
        
        # Criar instancia sem inicializar modelo (sera carregado do arquivo)
        predictor = object.__new__(cls)
        predictor.model_type = model_data["model_type"]
        predictor.model = model_data["model"]
        predictor.scaler = model_data["scaler"]
        predictor.imputer = model_data.get("imputer", None)
        predictor.feature_columns = model_data["feature_columns"]
        predictor.feature_formulas = model_data.get("feature_formulas", {})
        predictor.is_trained = model_data["is_trained"]
        
        return predictor


def print_metrics(metrics: Dict[str, Any]):
    """Imprime métricas de forma formatada"""
    print("\n" + "="*50)
    print("MÉTRICAS DO MODELO")
    print("="*50)
    
    print("\n[TREINO]")
    print(f"   MAE:  {metrics['train']['mae']:.3f} gols")
    print(f"   RMSE: {metrics['train']['rmse']:.3f} gols")
    print(f"   R2:   {metrics['train']['r2']:.3f}")
    
    print("\n[TESTE]")
    print(f"   MAE:  {metrics['test']['mae']:.3f} gols")
    print(f"   RMSE: {metrics['test']['rmse']:.3f} gols")
    print(f"   R2:   {metrics['test']['r2']:.3f}")
    
    print(f"\n[CROSS-VALIDATION 5-fold]")
    print(f"   MAE:  {metrics['cv_mae']:.3f} +/- {metrics['cv_mae_std']:.3f} gols")
    
    if "feature_importance" in metrics:
        print("\n[IMPORTANCIA DAS FEATURES]")
        for _, row in metrics["feature_importance"].iterrows():
            bar = "#" * int(row["importance"] * 50)
            print(f"   {row['feature']:30s} [{bar:20s}] {row['importance']:.3f}")


def main():
    """Função para teste do módulo"""
    from feature_engineering import FeatureEngineer
    
    # Carregar features
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Execute primeiro 'python main.py features' para gerar features")
        return
    
    # Preparar dados
    X, y = engineer.prepare_training_data(features_df)
    
    print(f"Dataset: {len(X)} partidas")
    print(f"Média de gols: {y.mean():.2f}")
    print(f"Desvio padrão: {y.std():.2f}")
    
    # Treinar modelo
    predictor = GoalsPredictor(model_type="random_forest")
    metrics = predictor.train(X, y)
    
    # Mostrar métricas
    print_metrics(metrics)
    
    # Salvar modelo
    predictor.save()


if __name__ == "__main__":
    main()

