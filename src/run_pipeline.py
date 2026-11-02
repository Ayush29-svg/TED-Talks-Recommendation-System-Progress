"""
Master Runner for Milestone 1 and Milestone 2:
Module 1: Data Collection
Module 2: Data Exploration & Preprocessing
Module 3: Feature Engineering & Vectorization
Module 4: Recommendation Engine Development
"""
import os
import sys
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    logging.info("=" * 60)
    logging.info("STARTING FULL END-TO-END PIPELINE (MILESTONES 1 & 2)")
    logging.info("=" * 60)
    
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
    logging.info("\n--- [MILESTONE 2] STEP 5: RECOMMENDATION ENGINE TRAINING & EVALUATION ---")
    from recommendation_engine import train_and_evaluate_models
    models = train_and_evaluate_models()
    
    logging.info("\n" + "=" * 60)
    logging.info("MILESTONES 1 & 2 PIPELINE COMPLETED SUCCESSFULLY!")
    logging.info(f"Total Talks Catalogued: {summary['total_talks']}")
    logging.info(f"Collaborative Filtering Test RMSE: {models['evaluation_metrics']['cf_test_rmse']}")
    logging.info(f"Feature Artifacts: models/feature_artifacts.pkl")
    logging.info(f"Trained Models: models/recommendation_models.pkl")
    logging.info("=" * 60)

if __name__ == '__main__':
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    main()
