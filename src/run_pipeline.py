"""
Master Pipeline Runner for Milestones 1, 2, and 3:
Milestone 1: Data Collection, Preprocessing & EDA
Milestone 2: Feature Engineering, Vectorization & Recommendation Engine
Milestone 3: Evaluation Metrics, Trade-off Analysis & Final Model Selection
"""
import os
import sys
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    logging.info("=" * 65)
    logging.info("STARTING COMPLETE END-TO-END PIPELINE (MILESTONES 1, 2, AND 3)")
    logging.info("=" * 65)
    
    # Milestone 1: Module 1 - Data Collection
    logging.info("\n--- [MILESTONE 1] STEP 1: DATA COLLECTION ---")
    from data_collection import collect_data
    collect_data()
    
    # Milestone 1: Module 2 - Preprocessing
    logging.info("\n--- [MILESTONE 1] STEP 2: DATA PREPROCESSING ---")
    from data_preprocessing import run_preprocessing_pipeline
    df_cleaned, summary = run_preprocessing_pipeline()
    
    # Milestone 1: Module 2 - EDA
    logging.info("\n--- [MILESTONE 1] STEP 3: EXPLORATORY DATA ANALYSIS ---")
    from eda_analysis import generate_eda_charts
    generate_eda_charts()
    
    # Milestone 2: Module 3 - Feature Engineering & Vectorization
    logging.info("\n--- [MILESTONE 2] STEP 4: FEATURE ENGINEERING & VECTORIZATION ---")
    from feature_engineering import build_vectorizers
    artifacts = build_vectorizers()
    
    # Milestone 2: Module 4 - Model Training & Evaluation
    logging.info("\n--- [MILESTONE 2] STEP 5: RECOMMENDATION & SEARCH ENGINE TRAINING ---")
    from recommendation_engine import train_and_evaluate_models
    models = train_and_evaluate_models()
    from search_engine import train_and_save_search_model
    train_and_save_search_model()
    
    # Milestone 3: Module 5 - Evaluation Metrics & Comparative Analysis
    logging.info("\n--- [MILESTONE 3] STEP 6: EVALUATION METRICS & COMPARATIVE ANALYSIS ---")
    from evaluation_metrics import run_evaluation_suite
    eval_df, rating_metrics = run_evaluation_suite()

    # Export ultra-fast binary UI catalog for instant app startup
    import pandas as pd
    import pickle
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ui_cols = [
        'talk_id', 'title', 'main_speaker', 'speaker_occupation', 'description',
        'duration_minutes', 'views', 'comments', 'tags_string', 'tags_list',
        'dominant_sentiment', 'url', 'thumbnail_url', 'film_year', 'published_date',
        'languages', 'event', 'source',
    ]
    cleaned_csv = os.path.join(base_dir, 'data', 'processed', 'ted_talks_cleaned.csv')
    df_ui = pd.read_csv(cleaned_csv, usecols=lambda c: c in ui_cols, low_memory=False)
    df_ui['tags_string'] = df_ui['tags_string'].fillna('').astype(str).str.lower()
    ui_cache_path = os.path.join(base_dir, 'data', 'processed', 'ui_catalog.pkl')
    with open(ui_cache_path, 'wb') as uf:
        pickle.dump(df_ui, uf, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info(f"Saved compact binary UI catalog ({len(df_ui)} talks) to {ui_cache_path}")
    
    logging.info("\n" + "=" * 65)
    logging.info("MILESTONES 1, 2 & 3 PIPELINE COMPLETED SUCCESSFULLY!")
    logging.info(f"Total Talks Catalogued: {summary['total_talks']}")
    logging.info(f"Collaborative Filtering Test RMSE: {rating_metrics['CF_Test_RMSE']} | MAE: {rating_metrics['CF_Test_MAE']}")
    logging.info(f"Evaluation Reports Directory: evaluation_reports/")
    logging.info(f"Selected Production Architecture: {rating_metrics['Top_Model_Selected']}")
    logging.info("=" * 65)

if __name__ == '__main__':
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    main()
