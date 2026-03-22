import numpy as np
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler


class RemediationModel:
    def __init__(self):
        # MultiOutputClassifier with optimized LogisticRegression
        self.model = MultiOutputClassifier(LogisticRegression(
            max_iter=2000,
            solver='lbfgs',  # Better convergence for smaller datasets
            class_weight='balanced',  # Handle class imbalance
            C=1.0,  # Regularization strength (inverse)
            random_state=42,
            n_jobs=-1  # Use all processors
        ))
        self.scaler = StandardScaler()
        self.encoders = {}
        self.optimal_thresholds = {}  # Store tuned thresholds per output

    def encode_targets(self, y):
        """Encode target variables using LabelEncoder for each column."""
        y_encoded = y.copy()
        for col in y_encoded.columns:
            le = LabelEncoder()
            y_encoded[col] = le.fit_transform(y_encoded[col])
            self.encoders[col] = le
        return y_encoded

    def train(self, X_train, y_train):
        """Train the multi-output logistic regression model.
        
        Parameters:
        -----------
        X_train : array-like, shape (n_samples, n_features)
            Training features
        y_train : DataFrame
            Training targets (original, not encoded)
        """
        # Encode targets
        y_train_encoded = self.encode_targets(y_train)
        
        # Standardize features (important for logistic regression)
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train with class_weight='balanced' to handle class imbalance
        # LogisticRegression internally applies appropriate weights per class
        self.model.fit(X_train_scaled, y_train_encoded)

    def predict(self, X_test):
        X_test_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_test_scaled)

    def evaluate(self, X_test, y_test, y_pred):
        """
        Evaluate model performance with focus on macro F1 score for imbalanced data.
        """
        y_test_encoded = y_test.copy()
        for col in y_test_encoded.columns:
            le = self.encoders[col]
            y_test_encoded[col] = le.transform(y_test_encoded[col])
        
        # Store macro F1 scores
        macro_f1_scores = []
        weighted_f1_scores = []
        
        print("\n" + "="*70)
        print("MODEL EVALUATION - FOCUS ON MACRO F1 FOR CLASS IMBALANCE")
        print("="*70)
        
        # Evaluate each column separately
        for i, col in enumerate(y_test_encoded.columns):
            y_true = y_test_encoded[col]
            y_pred_col = y_pred[:, i]
            
            # Calculate macro and weighted F1 scores
            macro_f1 = f1_score(y_true, y_pred_col, average='macro', zero_division=0)
            weighted_f1 = f1_score(y_true, y_pred_col, average='weighted', zero_division=0)
            macro_f1_scores.append(macro_f1)
            weighted_f1_scores.append(weighted_f1)
            
            print(f"\n{'='*70}")
            print(f"Output: {col}")
            print(f"{'='*70}")
            print(f"Macro F1 Score:    {macro_f1:.4f}  (preferred for imbalanced data)")
            print(f"Weighted F1 Score: {weighted_f1:.4f}")
            print(f"\nDetailed Classification Report:")
            print(classification_report(
                y_true,
                y_pred_col,
                zero_division=0
            ))
        
        # Overall metrics
        print(f"\n{'='*70}")
        print("OVERALL METRICS ACROSS ALL OUTPUTS")
        print(f"{'='*70}")
        print(f"Average Macro F1 Score:    {np.mean(macro_f1_scores):.4f}")
        print(f"Average Weighted F1 Score: {np.mean(weighted_f1_scores):.4f}")
        print(f"Min Macro F1:              {np.min(macro_f1_scores):.4f}")
        print(f"Max Macro F1:              {np.max(macro_f1_scores):.4f}")
        print(f"{'='*70}\n")
        
        return {
            'macro_f1_scores': macro_f1_scores,
            'weighted_f1_scores': weighted_f1_scores,
            'mean_macro_f1': np.mean(macro_f1_scores),
            'mean_weighted_f1': np.mean(weighted_f1_scores)
        }
    
    def predict_proba(self, X_test):
        """
        Get prediction probabilities for all outputs.
        Useful for threshold tuning and confidence analysis.
        """
        X_test_scaled = self.scaler.transform(X_test)
        probas = []
        for estimator in self.model.estimators_:
            probas.append(estimator.predict_proba(X_test_scaled))
        return probas
    
    def print_class_imbalance_info(self, y_train):
        """
        Print information about class distribution and imbalance ratios.
        """
        print("\n" + "="*70)
        print("CLASS IMBALANCE ANALYSIS")
        print("="*70)
        
        for col in y_train.columns:
            value_counts = y_train[col].value_counts()
            total = len(y_train)
            
            print(f"\n{col}:")
            print(f"  Total samples: {total}")
            for class_label, count in value_counts.items():
                percentage = (count / total) * 100
                print(f"    {class_label}: {count:5d} ({percentage:5.1f}%)")
            
            # Imbalance ratio
            max_count = value_counts.max()
            min_count = value_counts.min()
            imbalance_ratio = max_count / min_count
            print(f"  Imbalance ratio: {imbalance_ratio:.2f}:1")
        print(f"{'='*70}\n")
    
    def tune_thresholds(self, X_val, y_val, metric='macro_f1', thresholds=None):
        """
        Find optimal classification thresholds for each output to maximize macro F1.
        
        Parameters:
        -----------
        X_val : array-like, shape (n_samples, n_features)
            Validation features
        y_val : DataFrame
            Validation targets (original, not encoded)
        metric : str, default='macro_f1'
            Metric to optimize ('macro_f1', 'weighted_f1', 'micro_f1')
        thresholds : array-like, default=None
            Thresholds to test. If None, tests np.arange(0.1, 0.95, 0.05)
        
        Returns:
        --------
        dict : Optimal threshold for each output column with corresponding score
        """
        if thresholds is None:
            thresholds = np.arange(0.1, 0.95, 0.05)
        
        # Get probability predictions
        probas = self.predict_proba(X_val)
        
        # Encode validation targets
        y_val_encoded = y_val.copy()
        for col in y_val_encoded.columns:
            le = self.encoders[col]
            y_val_encoded[col] = le.transform(y_val_encoded[col])
        
        print("\n" + "="*70)
        print("THRESHOLD TUNING - SEARCHING FOR OPTIMAL THRESHOLDS")
        print("="*70)
        print(f"Testing thresholds: {thresholds}")
        print(f"Optimization metric: {metric}\n")
        
        results = {}
        output_cols = y_val_encoded.columns.tolist()
        
        for i, col in enumerate(output_cols):
            y_true = y_val_encoded[col].values
            proba = probas[i]
            
            # Check if binary or multi-class
            is_binary = proba.shape[1] == 2
            
            best_threshold = 0.5
            best_score = -1
            threshold_scores = []
            
            # Test each threshold
            for threshold in thresholds:
                if is_binary:
                    # Binary: Apply threshold to positive class probability
                    y_pred_thresholded = (proba[:, 1] >= threshold).astype(int)
                else:
                    # Multi-class: No confidence-based biasing, just use argmax
                    # Threshold tuning doesn't meaningfully apply to multi-class
                    y_pred_thresholded = np.argmax(proba, axis=1)
                
                # Calculate metric
                if metric == 'macro_f1':
                    score = f1_score(y_true, y_pred_thresholded, average='macro', zero_division=0)
                elif metric == 'weighted_f1':
                    score = f1_score(y_true, y_pred_thresholded, average='weighted', zero_division=0)
                elif metric == 'micro_f1':
                    score = f1_score(y_true, y_pred_thresholded, average='micro', zero_division=0)
                else:
                    raise ValueError(f"Unknown metric: {metric}")
                
                threshold_scores.append(score)
                
                # Track best
                if score > best_score:
                    best_score = score
                    best_threshold = threshold
            
            self.optimal_thresholds[col] = best_threshold
            results[col] = {
                'optimal_threshold': best_threshold,
                'best_score': best_score,
                'threshold_scores': list(zip(thresholds, threshold_scores))
            }
            
            print(f"{col}:")
            print(f"  Optimal threshold: {best_threshold:.3f}")
            print(f"  Best {metric}:     {best_score:.4f}")
            print(f"  Default (0.5):     {threshold_scores[np.argmin(np.abs(thresholds - 0.5))]:.4f}")
            print()
        
        print(f"{'='*70}\n")
        return results
    
    def predict_with_thresholds(self, X_test, thresholds=None):
        """
        Make predictions using custom thresholds for each output.
        
        Parameters:
        -----------
        X_test : array-like, shape (n_samples, n_features)
            Test features
        thresholds : dict, default=None
            Dictionary mapping column names to thresholds.
            If None, uses self.optimal_thresholds from tune_thresholds().
        
        Returns:
        --------
        array-like, shape (n_samples, n_outputs)
            Class predictions using custom thresholds
        """
        if thresholds is None:
            if not self.optimal_thresholds:
                raise ValueError(
                    "No thresholds provided and optimal_thresholds not set. "
                    "Call tune_thresholds() first or pass thresholds dict."
                )
            thresholds = self.optimal_thresholds
        
        probas = self.predict_proba(X_test)
        output_cols = list(self.encoders.keys())
        predictions = []
        
        for i, col in enumerate(output_cols):
            proba = probas[i]
            threshold = thresholds.get(col, 0.5)
            
            # Apply threshold logic
            if proba.shape[1] == 2:
                # Binary: Apply threshold to positive class probability
                pred_col = (proba[:, 1] >= threshold).astype(int)
            else:
                # Multi-class: No confidence-based biasing, just use argmax
                pred_col = np.argmax(proba, axis=1)
            
            predictions.append(pred_col)
        
        return np.column_stack(predictions)
    
    def evaluate_with_thresholds(self, X_test, y_test, y_pred_thresholded):
        """
        Evaluate model predictions that used custom thresholds.
        
        Parameters:
        -----------
        X_test : array-like (for consistency, though not used here)
        y_test : DataFrame
            Test targets (original, not encoded)
        y_pred_thresholded : array-like
            Predictions from predict_with_thresholds()
        
        Returns:
        --------
        dict : Evaluation metrics including macro F1 scores
        """
        y_test_encoded = y_test.copy()
        for col in y_test_encoded.columns:
            le = self.encoders[col]
            y_test_encoded[col] = le.transform(y_test_encoded[col])
        
        macro_f1_scores = []
        weighted_f1_scores = []
        
        print("\n" + "="*70)
        print("EVALUATION WITH TUNED THRESHOLDS")
        print("="*70)
        
        for i, col in enumerate(y_test_encoded.columns):
            y_true = y_test_encoded[col]
            y_pred_col = y_pred_thresholded[:, i]
            
            macro_f1 = f1_score(y_true, y_pred_col, average='macro', zero_division=0)
            weighted_f1 = f1_score(y_true, y_pred_col, average='weighted', zero_division=0)
            macro_f1_scores.append(macro_f1)
            weighted_f1_scores.append(weighted_f1)
            
            print(f"\n{'='*70}")
            print(f"Output: {col} (threshold: {self.optimal_thresholds.get(col, 0.5):.3f})")
            print(f"{'='*70}")
            print(f"Macro F1 Score:    {macro_f1:.4f}")
            print(f"Weighted F1 Score: {weighted_f1:.4f}")
            print(f"\nDetailed Classification Report:")
            print(classification_report(
                y_true,
                y_pred_col,
                zero_division=0
            ))
        
        print(f"\n{'='*70}")
        print("OVERALL METRICS WITH TUNED THRESHOLDS")
        print(f"{'='*70}")
        print(f"Average Macro F1 Score:    {np.mean(macro_f1_scores):.4f}")
        print(f"Average Weighted F1 Score: {np.mean(weighted_f1_scores):.4f}")
        print(f"Min Macro F1:              {np.min(macro_f1_scores):.4f}")
        print(f"Max Macro F1:              {np.max(macro_f1_scores):.4f}")
        print(f"{'='*70}\n")
        
        return {
            'macro_f1_scores': macro_f1_scores,
            'weighted_f1_scores': weighted_f1_scores,
            'mean_macro_f1': np.mean(macro_f1_scores),
            'mean_weighted_f1': np.mean(weighted_f1_scores)
        }