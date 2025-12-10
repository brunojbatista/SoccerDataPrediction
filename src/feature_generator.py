"""
Modulo para geracao automatica de features.
Cria features aleatorias combinando operacoes matematicas e transformacoes.
"""
import os
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from itertools import combinations

import config


class FeatureGenerator:
    """Gera features automaticamente usando combinacoes e transformacoes"""
    
    # Operacoes matematicas entre duas features
    BINARY_OPERATIONS = {
        "add": lambda a, b: a + b,
        "subtract": lambda a, b: a - b,
        "multiply": lambda a, b: a * b,
        "divide": lambda a, b: np.where(b != 0, a / b, 0),
        "max": lambda a, b: np.maximum(a, b),
        "min": lambda a, b: np.minimum(a, b),
        "avg": lambda a, b: (a + b) / 2,
    }
    
    # Transformacoes unarias
    UNARY_OPERATIONS = {
        "log": lambda x: np.log1p(np.abs(x)),  # log(|x| + 1)
        "sqrt": lambda x: np.sqrt(np.abs(x)),
        "square": lambda x: x ** 2,
        "cube": lambda x: x ** 3,
        "inverse": lambda x: np.where(x != 0, 1 / x, 0),
        "abs": lambda x: np.abs(x),
        "sign": lambda x: np.sign(x),
    }
    
    # Simbolos para formulas legíveis
    BINARY_SYMBOLS = {
        "add": "+",
        "subtract": "-",
        "multiply": "*",
        "divide": "/",
        "max": "max",
        "min": "min",
        "avg": "avg",
    }
    
    def __init__(self, random_seed: int = None):
        self.random_seed = random_seed or config.RANDOM_STATE
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        
        self.registry = {
            "generated_at": None,
            "random_seed": self.random_seed,
            "total_features": 0,
            "base_features": [],
            "features": {},
            "selection": None
        }
        
        self.generated_df = None
    
    def _get_base_features(self, df: pd.DataFrame) -> List[str]:
        """Retorna lista de features base numericas"""
        # Excluir colunas de identificacao e target
        exclude = ["match_id", "date", "home_team", "away_team", 
                   "home_team_id", "away_team_id", "total_goals", "h2h_n_matches"]
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        base_features = [c for c in numeric_cols if c not in exclude]
        
        return base_features
    
    def _generate_feature_name(self, operation: str, operands: List[str]) -> str:
        """Gera nome unico para a feature"""
        if len(operands) == 1:
            return f"{operands[0]}_{operation}"
        else:
            # Simplificar nomes
            op1 = operands[0].replace("_", "")[:15]
            op2 = operands[1].replace("_", "")[:15]
            return f"{op1}_{operation}_{op2}"
    
    def _generate_formula(self, operation: str, operands: List[str], op_type: str) -> str:
        """Gera formula legivel para a feature"""
        if op_type == "unary":
            return f"{operation}({operands[0]})"
        else:
            symbol = self.BINARY_SYMBOLS.get(operation, operation)
            if symbol in ["+", "-", "*", "/"]:
                return f"{operands[0]} {symbol} {operands[1]}"
            else:
                return f"{symbol}({operands[0]}, {operands[1]})"
    
    def generate_binary_features(
        self, 
        df: pd.DataFrame, 
        base_features: List[str],
        count: int
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Gera features combinando pares de features base"""
        
        new_features = {}
        new_data = {}
        
        # Gerar todas as combinacoes possiveis
        all_pairs = list(combinations(base_features, 2))
        all_operations = list(self.BINARY_OPERATIONS.keys())
        
        # Selecionar aleatoriamente
        generated = 0
        attempts = 0
        max_attempts = count * 10
        
        while generated < count and attempts < max_attempts:
            attempts += 1
            
            # Escolher par e operacao aleatoriamente
            pair = random.choice(all_pairs)
            operation = random.choice(all_operations)
            
            feature_name = self._generate_feature_name(operation, list(pair))
            
            # Evitar duplicatas
            if feature_name in new_features or feature_name in df.columns:
                continue
            
            # Calcular feature
            try:
                op_func = self.BINARY_OPERATIONS[operation]
                values = op_func(df[pair[0]].values, df[pair[1]].values)
                
                # Verificar se a feature eh valida (nao toda NaN ou constante)
                if np.isnan(values).all() or np.std(values) == 0:
                    continue
                
                new_data[feature_name] = values
                new_features[feature_name] = {
                    "type": "binary_combination",
                    "operation": operation,
                    "operands": list(pair),
                    "formula": self._generate_formula(operation, list(pair), "binary")
                }
                generated += 1
                
            except Exception:
                continue
        
        result_df = pd.DataFrame(new_data)
        return result_df, new_features
    
    def generate_unary_features(
        self, 
        df: pd.DataFrame, 
        base_features: List[str],
        count: int
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Gera features aplicando transformacoes unarias"""
        
        new_features = {}
        new_data = {}
        
        all_operations = list(self.UNARY_OPERATIONS.keys())
        
        generated = 0
        attempts = 0
        max_attempts = count * 10
        
        while generated < count and attempts < max_attempts:
            attempts += 1
            
            feature = random.choice(base_features)
            operation = random.choice(all_operations)
            
            feature_name = self._generate_feature_name(operation, [feature])
            
            if feature_name in new_features or feature_name in df.columns:
                continue
            
            try:
                op_func = self.UNARY_OPERATIONS[operation]
                values = op_func(df[feature].values)
                
                if np.isnan(values).all() or np.std(values) == 0:
                    continue
                
                # Substituir inf por NaN
                values = np.where(np.isinf(values), np.nan, values)
                
                new_data[feature_name] = values
                new_features[feature_name] = {
                    "type": "unary_transformation",
                    "operation": operation,
                    "operands": [feature],
                    "formula": self._generate_formula(operation, [feature], "unary")
                }
                generated += 1
                
            except Exception:
                continue
        
        result_df = pd.DataFrame(new_data)
        return result_df, new_features
    
    def generate_interaction_features(
        self, 
        df: pd.DataFrame, 
        base_features: List[str],
        count: int
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Gera features de interacao (home vs away)"""
        
        new_features = {}
        new_data = {}
        
        # Identificar pares home/away
        home_features = [f for f in base_features if "home" in f.lower()]
        away_features = [f for f in base_features if "away" in f.lower()]
        
        operations = ["add", "subtract", "divide", "multiply"]
        
        generated = 0
        attempts = 0
        max_attempts = count * 10
        
        while generated < count and attempts < max_attempts:
            attempts += 1
            
            home_f = random.choice(home_features) if home_features else random.choice(base_features)
            away_f = random.choice(away_features) if away_features else random.choice(base_features)
            operation = random.choice(operations)
            
            feature_name = f"interaction_{operation}_{generated}"
            
            if feature_name in new_features:
                continue
            
            try:
                op_func = self.BINARY_OPERATIONS[operation]
                values = op_func(df[home_f].values, df[away_f].values)
                
                if np.isnan(values).all() or np.std(values) == 0:
                    continue
                
                values = np.where(np.isinf(values), np.nan, values)
                
                new_data[feature_name] = values
                new_features[feature_name] = {
                    "type": "interaction",
                    "operation": operation,
                    "operands": [home_f, away_f],
                    "formula": self._generate_formula(operation, [home_f, away_f], "binary"),
                    "description": f"Interacao entre {home_f} e {away_f}"
                }
                generated += 1
                
            except Exception:
                continue
        
        result_df = pd.DataFrame(new_data)
        return result_df, new_features
    
    def generate_polynomial_features(
        self, 
        df: pd.DataFrame, 
        base_features: List[str],
        count: int
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Gera features polinomiais (combinacoes de grau 2)"""
        
        new_features = {}
        new_data = {}
        
        generated = 0
        attempts = 0
        max_attempts = count * 10
        
        while generated < count and attempts < max_attempts:
            attempts += 1
            
            # Escolher 2 ou 3 features
            n_features = random.choice([2, 3])
            selected = random.sample(base_features, min(n_features, len(base_features)))
            
            feature_name = f"poly_{'_'.join([f[:8] for f in selected])}"
            
            if feature_name in new_features or feature_name in df.columns:
                continue
            
            try:
                values = np.ones(len(df))
                for f in selected:
                    values = values * df[f].values
                
                if np.isnan(values).all() or np.std(values) == 0:
                    continue
                
                values = np.where(np.isinf(values), np.nan, values)
                
                new_data[feature_name] = values
                new_features[feature_name] = {
                    "type": "polynomial",
                    "operation": "product",
                    "operands": selected,
                    "formula": " * ".join(selected),
                    "degree": len(selected)
                }
                generated += 1
                
            except Exception:
                continue
        
        result_df = pd.DataFrame(new_data)
        return result_df, new_features
    
    def generate_features(
        self, 
        df: pd.DataFrame, 
        count: int = 100,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Gera features aleatorias de todos os tipos.
        
        Args:
            df: DataFrame com features base
            count: Numero total de features a gerar
            verbose: Se True, mostra progresso
        
        Returns:
            DataFrame com features originais + geradas
        """
        base_features = self._get_base_features(df)
        self.registry["base_features"] = base_features
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"GERACAO AUTOMATICA DE FEATURES")
            print(f"{'='*60}")
            print(f"Features base: {len(base_features)}")
            print(f"Features a gerar: {count}")
        
        # Distribuir entre tipos
        binary_count = int(count * 0.35)
        unary_count = int(count * 0.25)
        interaction_count = int(count * 0.25)
        polynomial_count = count - binary_count - unary_count - interaction_count
        
        all_new_features = {}
        all_new_data = []
        
        # Gerar cada tipo
        if verbose:
            print(f"\nGerando {binary_count} features binarias...")
        binary_df, binary_features = self.generate_binary_features(df, base_features, binary_count)
        all_new_features.update(binary_features)
        if not binary_df.empty:
            all_new_data.append(binary_df)
        
        if verbose:
            print(f"Gerando {unary_count} features unarias...")
        unary_df, unary_features = self.generate_unary_features(df, base_features, unary_count)
        all_new_features.update(unary_features)
        if not unary_df.empty:
            all_new_data.append(unary_df)
        
        if verbose:
            print(f"Gerando {interaction_count} features de interacao...")
        interaction_df, interaction_features = self.generate_interaction_features(df, base_features, interaction_count)
        all_new_features.update(interaction_features)
        if not interaction_df.empty:
            all_new_data.append(interaction_df)
        
        if verbose:
            print(f"Gerando {polynomial_count} features polinomiais...")
        polynomial_df, polynomial_features = self.generate_polynomial_features(df, base_features, polynomial_count)
        all_new_features.update(polynomial_features)
        if not polynomial_df.empty:
            all_new_data.append(polynomial_df)
        
        # Combinar todas as features
        if all_new_data:
            new_features_df = pd.concat(all_new_data, axis=1)
            result_df = pd.concat([df.reset_index(drop=True), new_features_df.reset_index(drop=True)], axis=1)
        else:
            result_df = df.copy()
        
        # Atualizar registry
        self.registry["generated_at"] = datetime.now().isoformat()
        self.registry["total_features"] = len(all_new_features)
        self.registry["features"] = all_new_features
        
        self.generated_df = result_df
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"RESUMO DA GERACAO")
            print(f"{'='*60}")
            print(f"Features binarias geradas: {len(binary_features)}")
            print(f"Features unarias geradas: {len(unary_features)}")
            print(f"Features de interacao geradas: {len(interaction_features)}")
            print(f"Features polinomiais geradas: {len(polynomial_features)}")
            print(f"Total de novas features: {len(all_new_features)}")
            print(f"Total de colunas no DataFrame: {len(result_df.columns)}")
        
        return result_df
    
    def save_registry(self, filepath: Optional[str] = None):
        """Salva registro das features em JSON"""
        filepath = filepath or os.path.join(config.DATA_DIR, "features_registry.json")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, indent=2, ensure_ascii=False)
        
        print(f"Registry salvo em: {filepath}")
    
    def load_registry(self, filepath: Optional[str] = None) -> Dict:
        """Carrega registro das features"""
        filepath = filepath or os.path.join(config.DATA_DIR, "features_registry.json")
        
        with open(filepath, "r", encoding="utf-8") as f:
            self.registry = json.load(f)
        
        return self.registry
    
    def save_features(self, df: pd.DataFrame, filepath: Optional[str] = None):
        """Salva DataFrame com features geradas"""
        filepath = filepath or os.path.join(config.DATA_DIR, "generated_features.csv")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        df.to_csv(filepath, index=False)
        print(f"Features salvas em: {filepath}")
    
    def load_features(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """Carrega DataFrame com features geradas"""
        filepath = filepath or os.path.join(config.DATA_DIR, "generated_features.csv")
        return pd.read_csv(filepath)
    
    def get_generated_feature_names(self) -> List[str]:
        """Retorna lista de nomes das features geradas"""
        return list(self.registry.get("features", {}).keys())


def main():
    """Funcao para teste do modulo"""
    from feature_engineering import FeatureEngineer
    
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Execute primeiro 'python main.py features'")
        return
    
    generator = FeatureGenerator()
    result_df = generator.generate_features(features_df, count=50, verbose=True)
    
    generator.save_registry()
    generator.save_features(result_df)
    
    print("\nExemplo de features geradas:")
    for name, info in list(generator.registry["features"].items())[:5]:
        print(f"  {name}: {info['formula']}")


if __name__ == "__main__":
    main()

