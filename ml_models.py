import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging
from sklearn.linear_model import SGDClassifier, SGDRegressor

class LogisticsMLPipeline:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.model_folder = 'models'
        os.makedirs(self.model_folder, exist_ok=True)
        
        # Define target columns
        self.regression_target = 'delay_expected_minutes'
        self.classification_targets = ['is_rerouted', 'resource_allocation_code', 'shipment_feasible']
        
        # Define algorithms
        self.algorithms = {
            'KNN': {
                'classifier': KNeighborsClassifier(),
                'regressor': KNeighborsRegressor()
            },
            'Decision_Tree': {
                'classifier': DecisionTreeClassifier(),
                'regressor': DecisionTreeRegressor()
            },
            'Huber': {
                'classifier': SGDClassifier(),
                'regressor': SGDRegressor()
            }
        }

    def prepare_data(self, dataset):
        """Prepare data for training"""
        # Remove target columns from features
        target_columns = [self.regression_target] + self.classification_targets
        feature_columns = [col for col in dataset.columns if col not in target_columns]
        
        X = dataset[feature_columns].copy()
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        return X, feature_columns

    def save_model(self, model, model_name, algorithm, task_type):
        """Save model to disk"""
        filename = f"{model_name}_{algorithm}_{task_type}.pkl"
        filepath = os.path.join(self.model_folder, filename)
        joblib.dump(model, filepath)
        logging.info(f"Model saved: {filepath}")

    def load_model(self, model_name, algorithm, task_type):
        """Load model from disk"""
        filename = f"{model_name}_{algorithm}_{task_type}.pkl"
        filepath = os.path.join(self.model_folder, filename)
        
        if os.path.exists(filepath):
            model = joblib.load(filepath)
            logging.info(f"Model loaded: {filepath}")
            return model
        return None

    def save_scaler(self, scaler, name):
        """Save scaler to disk"""
        filename = f"scaler_{name}.pkl"
        filepath = os.path.join(self.model_folder, filename)
        joblib.dump(scaler, filepath)

    def load_scaler(self, name):
        """Load scaler from disk"""
        filename = f"scaler_{name}.pkl"
        filepath = os.path.join(self.model_folder, filename)
        
        if os.path.exists(filepath):
            return joblib.load(filepath)
        return None

    def train_classifiers(self, dataset):
        """Train classification models for all classification targets"""
        X, feature_columns = self.prepare_data(dataset)
        results = {}
        
        # Load or create scaler
        scaler = self.load_scaler('classification')
        if scaler is None:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.save_scaler(scaler, 'classification')
        else:
            X_scaled = scaler.transform(X)
        
        self.scalers['classification'] = scaler
        
        for target in self.classification_targets:
            results[target] = {}
            y = dataset[target]
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, stratify=y
            )
            
            for algo_name, algo_config in self.algorithms.items():
                if 'classifier' not in algo_config:
                    continue
                
                # Try to load existing model
                model = self.load_model(target, algo_name, 'classifier')
                
                if model is None:
                    # Train new model
                    model = algo_config['classifier']
                    model.fit(X_train, y_train)
                    self.save_model(model, target, algo_name, 'classifier')
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division='warn')
                recall = recall_score(y_test, y_pred, average='weighted', zero_division='warn')
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division='warn')
                
                results[target][algo_name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
                }
                
                # Store model for predictions
                if target not in self.models:
                    self.models[target] = {}
                self.models[target][algo_name] = model
        
        return results

    def train_regressors(self, dataset):
        """Train regression models"""
        X, feature_columns = self.prepare_data(dataset)
        results = {}
        
        # Load or create scaler
        scaler = self.load_scaler('regression')
        if scaler is None:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.save_scaler(scaler, 'regression')
        else:
            X_scaled = scaler.transform(X)
        
        self.scalers['regression'] = scaler
        
        target = self.regression_target
        y = dataset[target]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        results[target] = {}
        
        for algo_name, algo_config in self.algorithms.items():
            if 'regressor' not in algo_config:
                continue
            
            # Try to load existing model
            model = self.load_model(target, algo_name, 'regressor')
            
            if model is None:
                # Train new model
                model = algo_config['regressor']
                model.fit(X_train, y_train)
                self.save_model(model, target, algo_name, 'regressor')
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mse)
            
            results[target][algo_name] = {
                'mse': mse,
                'mae': mae,
                'rmse': rmse,
                'r2_score': r2,
                'predictions_sample': y_pred[:10].tolist(),
                'actual_sample': y_test.iloc[:10].tolist() if hasattr(y_test, 'iloc') else list(y_test[:10])
            }
            
            # Store model for predictions
            if target not in self.models:
                self.models[target] = {}
            self.models[target][algo_name] = model
        
        return results

    def predict_single(self, input_data, feature_columns):
        """Make predictions for single input"""
        # Prepare input data
        input_df = pd.DataFrame([input_data])
        
        # Ensure all feature columns are present
        for col in feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        
        input_df = input_df[feature_columns]
        input_df = input_df.fillna(0)
        
        predictions = {}
        
        # Regression predictions
        if 'regression' in self.scalers:
            X_scaled = self.scalers['regression'].transform(input_df)
            
            if self.regression_target in self.models:
                predictions['regression'] = {}
                for algo_name, model in self.models[self.regression_target].items():
                    pred = model.predict(X_scaled)[0]
                    predictions['regression'][algo_name] = float(pred)
        
        # Classification predictions
        if 'classification' in self.scalers:
            X_scaled = self.scalers['classification'].transform(input_df)
            
            predictions['classification'] = {}
            for target in self.classification_targets:
                if target in self.models:
                    predictions['classification'][target] = {}
                    for algo_name, model in self.models[target].items():
                        pred = model.predict(X_scaled)[0]
                        predictions['classification'][target][algo_name] = int(pred)
        
        return predictions

    def predict_batch(self, batch_data, feature_columns):
        """Make predictions for batch data"""
        # Prepare batch data
        batch_df = batch_data.copy()
        
        # Ensure all feature columns are present
        for col in feature_columns:
            if col not in batch_df.columns:
                batch_df[col] = 0
        
        batch_df = batch_df[feature_columns]
        batch_df = batch_df.fillna(0)
        
        results = []
        
        for idx, row in batch_df.iterrows():
            input_data = row.to_dict()
            predictions = self.predict_single(input_data, feature_columns)
            
            result = {
                'index': idx,
                'input': input_data,
                'predictions': predictions
            }
            results.append(result)
        
        return results
