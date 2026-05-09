import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import base64
import io
import json
from scipy import stats
import logging

class DataProcessor:
    def __init__(self):
        self.target_columns = ['delay_expected_minutes', 'is_rerouted', 'resource_allocation_code', 'shipment_feasible']
    
    def perform_eda(self, dataset):
        """Perform comprehensive Exploratory Data Analysis"""
        results = {}
        
        try:
            # Basic statistics
            results['basic_stats'] = self.get_basic_statistics(dataset)
            
            # Missing values
            results['missing_values'] = self.get_missing_values_info(dataset)
            
            # Target variable analysis
            results['target_analysis'] = self.analyze_target_variables(dataset)
            
            # Correlation analysis
            results['correlation'] = self.get_correlation_analysis(dataset)
            
            # Feature distributions
            results['distributions'] = self.get_feature_distributions(dataset)
            
            # Outlier analysis
            results['outliers'] = self.detect_outliers(dataset)
            
        except Exception as e:
            logging.error(f"Error in EDA analysis: {str(e)}")
            results['error'] = str(e)
        
        return results
    
    def get_basic_statistics(self, dataset):
        """Get basic statistical information"""
        stats = {}
        
        stats['shape'] = dataset.shape
        stats['columns'] = list(dataset.columns)
        stats['dtypes'] = dataset.dtypes.to_dict()
        
        # Numeric columns statistics
        numeric_cols = dataset.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats['numeric_summary'] = dataset[numeric_cols].describe().to_dict()
        
        # Categorical columns statistics
        categorical_cols = dataset.select_dtypes(exclude=[np.number]).columns
        if len(categorical_cols) > 0:
            stats['categorical_summary'] = {}
            for col in categorical_cols:
                stats['categorical_summary'][col] = {
                    'unique_count': dataset[col].nunique(),
                    'most_frequent': dataset[col].mode().iloc[0] if len(dataset[col].mode()) > 0 else None,
                    'frequency': dataset[col].value_counts().head().to_dict()
                }
        
        return stats
    
    def get_missing_values_info(self, dataset):
        """Analyze missing values"""
        missing_info = {}
        
        missing_counts = dataset.isnull().sum()
        missing_percentages = (missing_counts / len(dataset)) * 100
        
        missing_info['counts'] = missing_counts.to_dict()
        missing_info['percentages'] = missing_percentages.to_dict()
        missing_info['total_missing'] = missing_counts.sum()
        
        return missing_info
    
    def analyze_target_variables(self, dataset):
        """Analyze target variables"""
        target_analysis = {}
        
        for target in self.target_columns:
            if target in dataset.columns:
                target_analysis[target] = {}
                
                if target == 'delay_expected_minutes':
                    # Regression target analysis
                    target_analysis[target]['type'] = 'regression'
                    target_analysis[target]['mean'] = float(dataset[target].mean())
                    target_analysis[target]['median'] = float(dataset[target].median())
                    target_analysis[target]['std'] = float(dataset[target].std())
                    target_analysis[target]['min'] = float(dataset[target].min())
                    target_analysis[target]['max'] = float(dataset[target].max())
                    target_analysis[target]['skewness'] = float(stats.skew(dataset[target].dropna()))
                    target_analysis[target]['kurtosis'] = float(stats.kurtosis(dataset[target].dropna()))
                else:
                    # Classification target analysis
                    target_analysis[target]['type'] = 'classification'
                    target_analysis[target]['unique_values'] = dataset[target].unique().tolist()
                    target_analysis[target]['value_counts'] = dataset[target].value_counts().to_dict()
                    target_analysis[target]['class_distribution'] = (dataset[target].value_counts() / len(dataset)).to_dict()
        
        return target_analysis
    
    def get_correlation_analysis(self, dataset):
        """Analyze correlations between numeric features"""
        correlation_info = {}
        
        # Select numeric columns
        numeric_cols = dataset.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 1:
            corr_matrix = dataset[numeric_cols].corr()
            correlation_info['matrix'] = corr_matrix.to_dict()
            
            # Find highly correlated pairs
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.7:  # Threshold for high correlation
                        high_corr_pairs.append({
                            'feature1': corr_matrix.columns[i],
                            'feature2': corr_matrix.columns[j],
                            'correlation': float(corr_val)
                        })
            
            correlation_info['high_correlations'] = high_corr_pairs
        
        return correlation_info
    
    def get_feature_distributions(self, dataset):
        """Analyze feature distributions"""
        distributions = {}
        
        # Analyze numeric features
        numeric_cols = dataset.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols[:10]:  # Limit to first 10 numeric columns
            try:
                distributions[col] = {
                    'type': 'numeric',
                    'mean': float(dataset[col].mean()),
                    'median': float(dataset[col].median()),
                    'std': float(dataset[col].std()),
                    'quartiles': {
                        'Q1': float(dataset[col].quantile(0.25)),
                        'Q2': float(dataset[col].quantile(0.5)),
                        'Q3': float(dataset[col].quantile(0.75))
                    },
                    'histogram_data': self.get_histogram_data(dataset[col])
                }
            except Exception as e:
                logging.warning(f"Error analyzing distribution for {col}: {str(e)}")
        
        return distributions
    
    def get_histogram_data(self, series):
        """Get histogram data for plotting"""
        try:
            counts, bins = np.histogram(series.dropna(), bins=20)
            return {
                'counts': counts.tolist(),
                'bins': bins.tolist()
            }
        except Exception:
            return {'counts': [], 'bins': []}
    
    def detect_outliers(self, dataset):
        """Detect outliers using IQR method"""
        outlier_info = {}
        
        numeric_cols = dataset.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols[:10]:  # Limit to first 10 columns
            try:
                Q1 = dataset[col].quantile(0.25)
                Q3 = dataset[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = dataset[(dataset[col] < lower_bound) | (dataset[col] > upper_bound)][col]
                
                outlier_info[col] = {
                    'outlier_count': len(outliers),
                    'outlier_percentage': (len(outliers) / len(dataset)) * 100,
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound),
                    'outlier_values_sample': outliers.head(10).tolist() if len(outliers) > 0 else []
                }
            except Exception as e:
                logging.warning(f"Error detecting outliers for {col}: {str(e)}")
        
        return outlier_info
    
    def get_eda_data(self, dataset):
        """Get EDA data for API endpoint"""
        return self.perform_eda(dataset)
