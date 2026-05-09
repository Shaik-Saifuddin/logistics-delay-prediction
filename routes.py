import os
import json
import pandas as pd
from flask import render_template, request, redirect, url_for, flash, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from app import app
from ml_models import LogisticsMLPipeline
from data_processor import DataProcessor
import logging

# Initialize ML pipeline
ml_pipeline = LogisticsMLPipeline()
data_processor = DataProcessor()

# Global variable to store dataset
dataset = None

def load_dataset():
    """Load the logistics dataset"""
    global dataset
    try:
        dataset_path = 'attached_assets/logistics_dataset_1756097678118.csv'
        if os.path.exists(dataset_path):
            dataset = pd.read_csv(dataset_path)
            logging.info(f"Dataset loaded successfully with shape: {dataset.shape}")
            return True
        else:
            logging.error(f"Dataset not found at {dataset_path}")
            return False
    except Exception as e:
        logging.error(f"Error loading dataset: {str(e)}")
        return False

@app.route('/')
def home():
    """Home page"""
    global dataset
    if dataset is None:
        load_dataset()
    
    dataset_info = None
    if dataset is not None:
        dataset_info = {
            'shape': dataset.shape,
            'columns': list(dataset.columns),
            'target_columns': ['delay_expected_minutes', 'is_rerouted', 'resource_allocation_code', 'shipment_feasible']
        }
    
    return render_template('home.html', dataset_info=dataset_info)

@app.route('/eda')
def eda():
    """Exploratory Data Analysis page"""
    global dataset
    if dataset is None:
        load_dataset()
    
    if dataset is None:
        flash('Dataset not available for analysis', 'error')
        return redirect(url_for('home'))
    
    # Perform EDA analysis
    eda_results = data_processor.perform_eda(dataset)
    
    return render_template('eda.html', eda_results=eda_results)

@app.route('/classifiers')
def classifiers():
    """Classifiers performance page"""
    global dataset
    if dataset is None:
        load_dataset()
    
    if dataset is None:
        flash('Dataset not available for training', 'error')
        return redirect(url_for('home'))
    
    # Train or load classifiers
    results = ml_pipeline.train_classifiers(dataset)
    
    return render_template('classifiers.html', results=results)

@app.route('/regressors')
def regressors():
    """Regressors performance page"""
    global dataset
    if dataset is None:
        load_dataset()
    
    if dataset is None:
        flash('Dataset not available for training', 'error')
        return redirect(url_for('home'))
    
    # Train or load regressors
    results = ml_pipeline.train_regressors(dataset)
    
    return render_template('regressors.html', results=results)

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    """Prediction page for single input and batch processing"""
    global dataset
    if dataset is None:
        load_dataset()
    
    if dataset is None:
        flash('Dataset not available for predictions', 'error')
        return redirect(url_for('home'))
    
    # Get feature columns (excluding target columns)
    target_columns = ['delay_expected_minutes', 'is_rerouted', 'resource_allocation_code', 'shipment_feasible']
    feature_columns = [col for col in dataset.columns if col not in target_columns]
    
    if request.method == 'POST':
        prediction_type = request.form.get('prediction_type')
        
        if prediction_type == 'single':
            # Single prediction
            try:
                # Get input values
                input_data = {}
                for col in feature_columns:
                    value = request.form.get(col)
                    if value:
                        input_data[col] = float(value) if col != 'shipment_id' else int(value)
                
                # Ensure models are trained/loaded before prediction
                if not ml_pipeline.models:
                    logging.info("Training models for first-time prediction")
                    ml_pipeline.train_classifiers(dataset)
                    ml_pipeline.train_regressors(dataset)
                
                # Make predictions
                logging.debug(f"Input data: {input_data}")
                logging.debug(f"Feature columns: {feature_columns}")
                predictions = ml_pipeline.predict_single(input_data, feature_columns)
                logging.debug(f"Predictions: {predictions}")
                
                return render_template('prediction.html', 
                                     feature_columns=feature_columns,
                                     predictions=predictions,
                                     input_data=input_data)
                
            except Exception as e:
                flash(f'Error making prediction: {str(e)}', 'error')
        
        elif prediction_type == 'batch':
            # Batch prediction
            try:
                if 'file' not in request.files:
                    flash('No file selected', 'error')
                    return redirect(request.url)
                
                file = request.files['file']
                if file.filename == '':
                    flash('No file selected', 'error')
                    return redirect(request.url)
                
                if file and file.filename and file.filename.endswith('.csv'):
                    filename = secure_filename(file.filename)
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(filepath)
                    
                    # Ensure models are trained/loaded before prediction
                    if not ml_pipeline.models:
                        logging.info("Training models for first-time batch prediction")
                        ml_pipeline.train_classifiers(dataset)
                        ml_pipeline.train_regressors(dataset)
                    
                    # Read and process batch file
                    batch_data = pd.read_csv(filepath)
                    batch_predictions = ml_pipeline.predict_batch(batch_data, feature_columns)
                    
                    # Clean up uploaded file
                    os.remove(filepath)
                    
                    return render_template('prediction.html',
                                         feature_columns=feature_columns,
                                         batch_predictions=batch_predictions)
                else:
                    flash('Please upload a CSV file', 'error')
                    
            except Exception as e:
                flash(f'Error processing batch file: {str(e)}', 'error')
    
    return render_template('prediction.html', feature_columns=feature_columns)

@app.route('/api/eda_data')
def api_eda_data():
    """API endpoint for EDA data"""
    global dataset
    if dataset is None:
        load_dataset()
    
    if dataset is None:
        return jsonify({'error': 'Dataset not available'}), 404
    
    eda_results = data_processor.get_eda_data(dataset)
    return jsonify(eda_results)

@app.errorhandler(404)
def not_found(error):
    return render_template('base.html', content='Page not found'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('base.html', content='Internal server error'), 500
