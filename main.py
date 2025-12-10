#!/usr/bin/env python3
"""
Soccer Goals Predictor - CLI Principal

Sistema de predição de gols em partidas de futebol usando Machine Learning.
Dados fornecidos por football-data.org

Uso:
    python main.py collect --competition PL --season 2023
    python main.py features
    python main.py train
    python main.py predict --home "Arsenal" --away "Chelsea"
    python main.py teams
"""
import argparse
import sys
import os

# Adicionar diretório raiz ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.data_collector import FootballDataCollector
from src.feature_engineering import FeatureEngineer
from src.model_trainer import GoalsPredictor, print_metrics
from src.model_optimizer import ModelOptimizer
from src.feature_generator import FeatureGenerator
from src.feature_selector import FeatureSelector
from src.automl import AutoMLOptimizer
from src.predictor import MatchPredictor, format_prediction


def cmd_collect(args):
    """Comando para coletar dados da API"""
    if not config.API_KEY:
        print("="*50)
        print("ERRO: API Key não configurada!")
        print("="*50)
        print("\n1. Registre-se em: https://www.football-data.org/client/register")
        print("2. Crie um arquivo .env na raiz do projeto com:")
        print("   FOOTBALL_DATA_API_KEY=sua_api_key_aqui")
        print("\nCompetições disponíveis:")
        for code, name in config.COMPETITIONS.items():
            print(f"   {code}: {name}")
        return
    
    collector = FootballDataCollector()
    
    print(f"\nColetando dados da competição: {args.competition}")
    print(f"Temporada(s): {args.start_season} até {args.end_season}")
    print("-" * 50)
    
    if args.start_season == args.end_season:
        df = collector.collect_season_data(args.competition, args.start_season)
    else:
        df = collector.collect_multiple_seasons(
            args.competition, 
            args.start_season, 
            args.end_season
        )
    
    if not df.empty:
        collector.save_to_csv(df)
        print(f"\nResumo:")
        print(f"  Total de partidas: {len(df)}")
        print(f"  Média de gols/jogo: {df['total_goals'].mean():.2f}")
        print(f"  Período: {df['date'].min().strftime('%Y-%m-%d')} até {df['date'].max().strftime('%Y-%m-%d')}")


def cmd_features(args):
    """Comando para gerar features"""
    collector = FootballDataCollector()
    
    try:
        df = collector.load_from_csv()
    except FileNotFoundError:
        print("Erro: Nenhum dado encontrado.")
        print("Execute primeiro: python main.py collect --competition PL --season 2023")
        return
    
    print(f"Gerando features a partir de {len(df)} partidas...")
    
    engineer = FeatureEngineer()
    features_df = engineer.generate_features(df)
    
    if not features_df.empty:
        engineer.save_features(features_df)
        
        print(f"\nResumo das Features:")
        print(f"  Partidas com features válidas: {len(features_df)}")
        
        print(f"\nCorrelação com Total de Gols:")
        for col in engineer.get_feature_columns():
            corr = features_df[col].corr(features_df["total_goals"])
            bar = "+" * int(abs(corr) * 20) if corr > 0 else "-" * int(abs(corr) * 20)
            print(f"  {col:35s} {bar} {corr:+.3f}")


def cmd_train(args):
    """Comando para treinar o modelo"""
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Features não encontradas.")
        print("Execute primeiro: python main.py features")
        return
    
    X, y = engineer.prepare_training_data(features_df)
    
    print(f"Dataset carregado: {len(X)} partidas")
    print(f"Média de gols: {y.mean():.2f}")
    print(f"Distribuição de gols:")
    for goals in range(0, 8):
        count = (y == goals).sum()
        pct = count / len(y) * 100
        bar = "#" * int(pct)
        print(f"  {goals} gols: [{bar:20s}] {pct:.1f}% ({count})")
    
    # Treinar modelo
    model_type = args.model if hasattr(args, 'model') else "random_forest"
    predictor = GoalsPredictor(model_type=model_type)
    metrics = predictor.train(X, y)
    
    # Mostrar métricas
    print_metrics(metrics)
    
    # Salvar modelo
    predictor.save()
    print(f"\nModelo salvo em: {config.MODEL_FILE}")
    print("Execute 'python main.py predict --home TIME1 --away TIME2' para fazer predições!")


def cmd_predict(args):
    """Comando para fazer predição"""
    predictor = MatchPredictor()
    
    if not predictor.load_data():
        return
    
    if not predictor.load_model():
        return
    
    result = predictor.predict(args.home, args.away)
    
    if result:
        print(format_prediction(result))


def cmd_teams(args):
    """Comando para listar times disponíveis"""
    predictor = MatchPredictor()
    
    if not predictor.load_data():
        return
    
    teams = predictor.list_teams()
    
    print(f"\nTimes disponíveis ({len(teams)}):")
    print("-" * 40)
    
    for _, row in teams.iterrows():
        print(f"  {row['name']}")


def cmd_info(args):
    """Comando para mostrar informações do sistema"""
    print("\n" + "="*50)
    print("SOCCER GOALS PREDICTOR")
    print("="*50)
    
    print("\n[CONFIGURACAO]")
    print(f"   Diretorio de dados: {config.DATA_DIR}")
    print(f"   Diretorio de modelos: {config.MODELS_DIR}")
    print(f"   API Key configurada: {'Sim' if config.API_KEY else 'Nao'}")
    
    # Verificar dados existentes
    print("\n[DADOS]")
    if os.path.exists(config.MATCHES_FILE):
        collector = FootballDataCollector()
        df = collector.load_from_csv()
        print(f"   Partidas coletadas: {len(df)}")
        print(f"   Periodo: {df['date'].min().strftime('%Y-%m-%d')} ate {df['date'].max().strftime('%Y-%m-%d')}")
    else:
        print("   Nenhum dado coletado ainda.")
    
    # Verificar features
    print("\n[FEATURES]")
    if os.path.exists(config.FEATURES_FILE):
        engineer = FeatureEngineer()
        features_df = engineer.load_features()
        print(f"   Features geradas: {len(features_df)} partidas")
    else:
        print("   Features nao geradas ainda.")
    
    # Verificar modelo
    print("\n[MODELO]")
    if os.path.exists(config.MODEL_FILE):
        print(f"   Modelo treinado: Sim")
        print(f"   Arquivo: {config.MODEL_FILE}")
    else:
        print("   Modelo nao treinado ainda.")
    
    print("\n[COMPETICOES DISPONIVEIS]")
    for code, name in config.COMPETITIONS.items():
        print(f"   {code}: {name}")
    
    print("\n" + "="*50)


def cmd_generate(args):
    """Comando para gerar features automaticamente"""
    import json
    
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Features base nao encontradas.")
        print("Execute primeiro: python main.py features")
        return
    
    print(f"Features base carregadas: {len(features_df)} partidas")
    
    # Gerar features
    generator = FeatureGenerator(random_seed=args.seed)
    result_df = generator.generate_features(features_df, count=args.count, verbose=True)
    
    # Salvar
    generator.save_registry()
    generator.save_features(result_df)
    
    print(f"\n{args.count} features geradas com sucesso!")
    print("Execute 'python main.py select' para selecionar as melhores.")


def cmd_select(args):
    """Comando para selecionar melhores features"""
    import json
    
    generator = FeatureGenerator()
    
    try:
        df = generator.load_features()
        registry = generator.load_registry()
    except FileNotFoundError:
        print("Erro: Features geradas nao encontradas.")
        print("Execute primeiro: python main.py generate")
        return
    
    print(f"Features carregadas: {len(df.columns)} colunas")
    
    # Selecionar features
    selector = FeatureSelector()
    selected = selector.select_features(df, method=args.method, top_n=args.top)
    
    # Mostrar resultado
    selector.print_selected_features(selected)
    
    # Salvar
    selector.save_selected_features(df)
    
    # Atualizar registry
    updated_registry = selector.update_registry(registry, args.method)
    
    registry_path = os.path.join(config.DATA_DIR, "features_registry.json")
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(updated_registry, f, indent=2, ensure_ascii=False)
    
    print(f"\nRegistry atualizado: {registry_path}")
    print("Execute 'python main.py optimize --save' para treinar com as features selecionadas.")


def cmd_auto_features(args):
    """Comando para pipeline completo: gerar, selecionar e otimizar"""
    import json
    
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Features base nao encontradas.")
        print("Execute primeiro: python main.py features")
        return
    
    print(f"\n{'='*60}")
    print("PIPELINE AUTOMATICO DE FEATURES")
    print(f"{'='*60}")
    print(f"Features base: {len(features_df)} partidas")
    print(f"Gerar: {args.count} features")
    print(f"Selecionar: top {args.top} por {args.method}")
    print(f"Otimizar: {args.optimize}")
    
    # 1. Gerar features
    print(f"\n{'='*60}")
    print("ETAPA 1: GERACAO DE FEATURES")
    print(f"{'='*60}")
    
    generator = FeatureGenerator(random_seed=args.seed)
    generated_df = generator.generate_features(features_df, count=args.count, verbose=True)
    generator.save_registry()
    generator.save_features(generated_df)
    
    # 2. Selecionar features
    print(f"\n{'='*60}")
    print("ETAPA 2: SELECAO DE FEATURES")
    print(f"{'='*60}")
    
    selector = FeatureSelector()
    selected = selector.select_features(generated_df, method=args.method, top_n=args.top)
    selector.print_selected_features(selected)
    selector.save_selected_features(generated_df)
    
    # Atualizar registry
    registry = generator.registry
    updated_registry = selector.update_registry(registry, args.method)
    
    registry_path = os.path.join(config.DATA_DIR, "features_registry.json")
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(updated_registry, f, indent=2, ensure_ascii=False)
    
    # 3. Otimizar modelo (se solicitado)
    if args.optimize:
        print(f"\n{'='*60}")
        print("ETAPA 3: OTIMIZACAO DO MODELO")
        print(f"{'='*60}")
        
        # Usar features selecionadas
        selected_df = selector.get_selected_dataframe(generated_df)
        
        # Preparar dados
        feature_cols = [c for c in selected_df.columns 
                       if c not in ["match_id", "date", "home_team", "away_team", 
                                   "home_team_id", "away_team_id", "total_goals"]]
        
        X = selected_df[feature_cols]
        y = selected_df["total_goals"]
        
        print(f"\nFeatures para otimizacao: {len(feature_cols)}")
        
        # Otimizar
        optimizer = ModelOptimizer()
        results = optimizer.optimize(X, y, verbose=True)
        
        # Salvar
        optimizer.save_best_model()
        optimizer.save_results_report()
        
        # Adicionar info de features ao registry
        updated_registry["optimization"] = {
            "features_used": feature_cols,
            "best_model": optimizer.best_config["name"] if optimizer.best_config else None,
            "best_mae": optimizer.best_score
        }
        
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(updated_registry, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print("PIPELINE COMPLETO!")
    print(f"{'='*60}")
    print(f"Registry: {registry_path}")
    print(f"Features geradas: data/generated_features.csv")
    print(f"Features selecionadas: data/selected_features.csv")
    if args.optimize:
        print(f"Modelo: {config.MODEL_FILE}")


def cmd_automl(args):
    """Comando AutoML - otimizacao automatica de features e modelo"""
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Features base nao encontradas.")
        print("Execute primeiro: python main.py features")
        return
    
    print(f"Features base carregadas: {len(features_df)} partidas")
    
    # Executar AutoML
    automl = AutoMLOptimizer()
    results = automl.run(
        base_features_df=features_df,
        iterations=args.iterations,
        min_features=args.min_features,
        max_features=args.max_features,
        generate_count=args.generate_count,
        selection_method=args.method,
        verbose=True
    )
    
    # Salvar
    if args.save:
        automl.save_best_model()
        automl.save_report()
        automl.save_feature_registry()
        
        print(f"\n{'='*60}")
        print("ARQUIVOS SALVOS:")
        print(f"  Modelo: {config.MODEL_FILE}")
        print(f"  Relatorio: models/automl_report.json")
        print(f"  Registry: data/features_registry.json")
    else:
        print("\nUse --save para salvar o melhor modelo encontrado.")


def cmd_optimize(args):
    """Comando para otimizar hiperparametros e encontrar melhor modelo"""
    engineer = FeatureEngineer()
    
    try:
        features_df = engineer.load_features()
    except FileNotFoundError:
        print("Erro: Features nao encontradas.")
        print("Execute primeiro: python main.py features")
        return
    
    X, y = engineer.prepare_training_data(features_df)
    
    print(f"Dataset carregado: {len(X)} partidas")
    print(f"Features: {len(X.columns)}")
    print(f"Media de gols: {y.mean():.2f}")
    
    # Otimizar
    optimizer = ModelOptimizer()
    results = optimizer.optimize(X, y, top_n=args.top, verbose=True)
    
    # Salvar melhor modelo
    if args.save:
        optimizer.save_best_model()
        optimizer.save_results_report()
    else:
        print("\nUse --save para salvar o melhor modelo encontrado.")


def main():
    """Função principal da CLI"""
    parser = argparse.ArgumentParser(
        description="Soccer Goals Predictor - Predição de gols usando ML",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  %(prog)s collect --competition PL --season 2023
  %(prog)s features
  %(prog)s automl --iterations 10 --save
  %(prog)s automl --iterations 20 --min-features 15 --max-features 40 --save
  %(prog)s predict --home "Arsenal" --away "Chelsea"
  %(prog)s generate --count 100
  %(prog)s select --method importance --top 20
  %(prog)s optimize --save
  %(prog)s teams
  %(prog)s info
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Comandos disponíveis")
    
    # Comando: collect
    collect_parser = subparsers.add_parser(
        "collect", 
        help="Coletar dados de partidas da API"
    )
    collect_parser.add_argument(
        "--competition", "-c",
        type=str,
        default="PL",
        help="Código da competição (PL, BL1, SA, PD, FL1, CL, BSA)"
    )
    collect_parser.add_argument(
        "--season", "-s",
        type=int,
        default=2023,
        help="Temporada (ano de início, ex: 2023 para 2023/24)"
    )
    collect_parser.add_argument(
        "--start-season",
        type=int,
        default=None,
        help="Primeira temporada para coletar múltiplas"
    )
    collect_parser.add_argument(
        "--end-season",
        type=int,
        default=None,
        help="Última temporada para coletar múltiplas"
    )
    collect_parser.set_defaults(func=lambda args: cmd_collect(args))
    
    # Comando: features
    features_parser = subparsers.add_parser(
        "features",
        help="Gerar features a partir dos dados coletados"
    )
    features_parser.set_defaults(func=cmd_features)
    
    # Comando: generate
    generate_parser = subparsers.add_parser(
        "generate",
        help="Gerar features automaticamente (combinacoes e transformacoes)"
    )
    generate_parser.add_argument(
        "--count", "-c",
        type=int,
        default=100,
        help="Numero de features a gerar (default: 100)"
    )
    generate_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed para reproducibilidade (default: 42)"
    )
    generate_parser.set_defaults(func=cmd_generate)
    
    # Comando: select
    select_parser = subparsers.add_parser(
        "select",
        help="Selecionar melhores features"
    )
    select_parser.add_argument(
        "--method", "-m",
        type=str,
        default="importance",
        choices=["correlation", "importance", "rfe", "mutual_info", "combined"],
        help="Metodo de selecao (default: importance)"
    )
    select_parser.add_argument(
        "--top", "-t",
        type=int,
        default=20,
        help="Numero de features a selecionar (default: 20)"
    )
    select_parser.set_defaults(func=cmd_select)
    
    # Comando: auto-features
    auto_parser = subparsers.add_parser(
        "auto-features",
        help="Pipeline completo: gerar, selecionar e opcionalmente otimizar"
    )
    auto_parser.add_argument(
        "--count", "-c",
        type=int,
        default=100,
        help="Numero de features a gerar (default: 100)"
    )
    auto_parser.add_argument(
        "--method", "-m",
        type=str,
        default="importance",
        choices=["correlation", "importance", "rfe", "mutual_info", "combined"],
        help="Metodo de selecao (default: importance)"
    )
    auto_parser.add_argument(
        "--top", "-t",
        type=int,
        default=20,
        help="Numero de features a selecionar (default: 20)"
    )
    auto_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed para reproducibilidade (default: 42)"
    )
    auto_parser.add_argument(
        "--optimize", "-o",
        action="store_true",
        help="Executar otimizacao do modelo apos selecao"
    )
    auto_parser.set_defaults(func=cmd_auto_features)
    
    # Comando: automl
    automl_parser = subparsers.add_parser(
        "automl",
        help="AutoML: otimizacao automatica de features e modelo (maximiza R2)"
    )
    automl_parser.add_argument(
        "--iterations", "-i",
        type=int,
        default=10,
        help="Numero de iteracoes/combinacoes a testar (default: 10)"
    )
    automl_parser.add_argument(
        "--min-features",
        type=int,
        default=10,
        help="Minimo de features a selecionar (default: 10)"
    )
    automl_parser.add_argument(
        "--max-features",
        type=int,
        default=50,
        help="Maximo de features a selecionar (default: 50)"
    )
    automl_parser.add_argument(
        "--generate-count",
        type=int,
        default=200,
        help="Features a gerar por iteracao (default: 200)"
    )
    automl_parser.add_argument(
        "--method", "-m",
        type=str,
        default="importance",
        choices=["correlation", "importance", "rfe", "mutual_info", "combined"],
        help="Metodo de selecao de features (default: importance)"
    )
    automl_parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Salvar melhor modelo e relatorios"
    )
    automl_parser.set_defaults(func=cmd_automl)
    
    # Comando: train
    train_parser = subparsers.add_parser(
        "train",
        help="Treinar modelo de Machine Learning"
    )
    train_parser.add_argument(
        "--model", "-m",
        type=str,
        default="random_forest",
        choices=["random_forest", "gradient_boosting"],
        help="Tipo de modelo (random_forest ou gradient_boosting)"
    )
    train_parser.set_defaults(func=cmd_train)
    
    # Comando: optimize
    optimize_parser = subparsers.add_parser(
        "optimize",
        help="Otimizar hiperparametros e encontrar melhor modelo"
    )
    optimize_parser.add_argument(
        "--top", "-t",
        type=int,
        default=10,
        help="Numero de melhores modelos para mostrar (default: 10)"
    )
    optimize_parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Salvar o melhor modelo encontrado"
    )
    optimize_parser.set_defaults(func=cmd_optimize)
    
    # Comando: predict
    predict_parser = subparsers.add_parser(
        "predict",
        help="Fazer predição para uma partida"
    )
    predict_parser.add_argument(
        "--home",
        type=str,
        required=True,
        help="Nome do time da casa"
    )
    predict_parser.add_argument(
        "--away",
        type=str,
        required=True,
        help="Nome do time visitante"
    )
    predict_parser.set_defaults(func=cmd_predict)
    
    # Comando: teams
    teams_parser = subparsers.add_parser(
        "teams",
        help="Listar times disponíveis nos dados"
    )
    teams_parser.set_defaults(func=cmd_teams)
    
    # Comando: info
    info_parser = subparsers.add_parser(
        "info",
        help="Mostrar informações do sistema"
    )
    info_parser.set_defaults(func=cmd_info)
    
    # Parse args
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Ajustar temporadas para collect
    if args.command == "collect":
        if args.start_season is None:
            args.start_season = args.season
        if args.end_season is None:
            args.end_season = args.start_season
    
    # Executar comando
    args.func(args)


if __name__ == "__main__":
    main()

