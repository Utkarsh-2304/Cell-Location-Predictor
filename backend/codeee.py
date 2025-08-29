import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
from datetime import datetime
import os
warnings.filterwarnings('ignore')

class InteractiveCellLocationPredictor:
    def __init__(self, model_type='ensemble'):
        """
        Initialize the Interactive Cell Location Predictor
        
        Parameters:
        model_type (str): 'random_forest', 'gradient_boost', 'ridge', or 'ensemble'
        """
        self.model_type = model_type
        self.scaler = RobustScaler()
        self.feature_columns = []
        self.results_df = None
        self.df = None
        
        # Initialize models based on type
        if model_type == 'random_forest':
            self.lat_model = RandomForestRegressor(
                n_estimators=200, 
                max_depth=15, 
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
            self.lon_model = RandomForestRegressor(
                n_estimators=200, 
                max_depth=15, 
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
        elif model_type == 'gradient_boost':
            self.lat_model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            )
            self.lon_model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            )
        elif model_type == 'ridge':
            self.lat_model = Ridge(alpha=1.0)
            self.lon_model = Ridge(alpha=1.0)
        else:  # ensemble
            self.lat_models = {
                'rf': RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42),
                'gb': GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=42),
                'ridge': Ridge(alpha=1.0)
            }
            self.lon_models = {
                'rf': RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42),
                'gb': GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, random_state=42),
                'ridge': Ridge(alpha=1.0)
            }
        
    def validate_csv_file(self, csv_file_path):
        """Validate if the CSV file exists and has required columns"""
        if not os.path.exists(csv_file_path):
            return False, f"File not found: {csv_file_path}"
        
        try:
            # Try to read the first few rows to check structure
            sample_df = pd.read_csv(csv_file_path, nrows=5)
            required_columns = ['Latitude', 'Longitude', 'All_Cell_Id']
            
            missing_columns = [col for col in required_columns if col not in sample_df.columns]
            if missing_columns:
                return False, f"Missing required columns: {missing_columns}"
            
            # Check for neighbor columns
            neighbor_columns = [col for col in sample_df.columns if 'Neighbor_RxLev_Band' in col or 'Neighbour_CellID_Band' in col]
            if len(neighbor_columns) < 2:
                return False, "Insufficient neighbor data columns found"
            
            return True, "File validation successful"
            
        except Exception as e:
            return False, f"Error reading file: {str(e)}"
    
    def load_data(self, csv_file_path):
        """Load and preprocess the CSV data"""
        try:
            self.df = pd.read_csv(csv_file_path)
            print(f"✓ Data loaded successfully: {self.df.shape[0]} records")
            print(f"✓ Columns found: {list(self.df.columns)}")
            
            # Basic data cleaning
            original_count = len(self.df)
            self.df = self.df.dropna(subset=['Latitude', 'Longitude'])
            cleaned_count = len(self.df)
            
            if cleaned_count < original_count:
                print(f"✓ Removed {original_count - cleaned_count} records with missing coordinates")
            
            print(f"✓ Final dataset: {cleaned_count} records ready for training")
            return True
            
        except Exception as e:
            print(f"✗ Error loading data: {e}")
            return False
    
    def create_features(self):
        """Create features for better prediction"""
        df_features = self.df.copy()
        
        # Basic features
        features = ['All_Cell_Id']
        
        # Add neighbor features
        rxlev_features = []
        cellid_features = []
        
        for i in range(1, 4):  # Check for up to 3 bands
            rxlev_col = f'Neighbor_RxLev_Band{i}'
            cellid_col = f'Neighbour_CellID_Band{i}'
            
            if rxlev_col in df_features.columns:
                features.append(rxlev_col)
                rxlev_features.append(rxlev_col)
            
            if cellid_col in df_features.columns:
                features.append(cellid_col)
                cellid_features.append(cellid_col)
        
        # Advanced engineered features
        if len(rxlev_features) >= 2:
            # Signal strength differences
            df_features['RxLev_Diff_B1_B2'] = df_features[rxlev_features[0]] - df_features[rxlev_features[1]]
            features.append('RxLev_Diff_B1_B2')
            
            if len(rxlev_features) >= 3:
                df_features['RxLev_Diff_B1_B3'] = df_features[rxlev_features[0]] - df_features[rxlev_features[2]]
                df_features['RxLev_Diff_B2_B3'] = df_features[rxlev_features[1]] - df_features[rxlev_features[2]]
                features.extend(['RxLev_Diff_B1_B3', 'RxLev_Diff_B2_B3'])
            
            # Statistical features
            df_features['RxLev_Mean'] = df_features[rxlev_features].mean(axis=1)
            df_features['RxLev_Std'] = df_features[rxlev_features].std(axis=1)
            df_features['RxLev_Min'] = df_features[rxlev_features].min(axis=1)
            df_features['RxLev_Max'] = df_features[rxlev_features].max(axis=1)
            df_features['RxLev_Range'] = df_features['RxLev_Max'] - df_features['RxLev_Min']
            
            features.extend(['RxLev_Mean', 'RxLev_Std', 'RxLev_Min', 'RxLev_Max', 'RxLev_Range'])
        
        # Update the main dataframe with new features
        self.df = df_features
        self.feature_columns = [col for col in features if col in self.df.columns]
        
        print(f"✓ Created {len(self.feature_columns)} features for training")
        return self.df[self.feature_columns].fillna(0)
    
    def train_ensemble_model(self, X_train, X_test, y_lat_train, y_lat_test, y_lon_train, y_lon_test):
        """Train ensemble model with multiple algorithms"""
        print("  → Training Random Forest models...")
        lat_predictions = {}
        lon_predictions = {}
        
        # Train individual models
        for name, model in self.lat_models.items():
            model.fit(X_train, y_lat_train)
            lat_predictions[name] = model.predict(X_test)
        
        for name, model in self.lon_models.items():
            model.fit(X_train, y_lon_train)
            lon_predictions[name] = model.predict(X_test)
        
        print("  → Combining predictions with weighted ensemble...")
        # Ensemble predictions (weighted average)
        weights = {'rf': 0.4, 'gb': 0.4, 'ridge': 0.2}
        
        y_lat_pred = sum(weights[name] * pred for name, pred in lat_predictions.items())
        y_lon_pred = sum(weights[name] * pred for name, pred in lon_predictions.items())
        
        return y_lat_pred, y_lon_pred
    
    def train_model(self, test_size=0.2):
        """Train the prediction models"""
        print("\n🔄 Starting model training process...")
        
        # Create features
        print("📊 Creating features...")
        X = self.create_features()
        y_lat = self.df['Latitude']
        y_lon = self.df['Longitude']
        
        # Split the data
        print("📋 Splitting data for training and testing...")
        X_train, X_test, y_lat_train, y_lat_test, y_lon_train, y_lon_test = train_test_split(
            X, y_lat, y_lon, test_size=test_size, random_state=42
        )
        
        print(f"  → Training set: {len(X_train)} samples")
        print(f"  → Test set: {len(X_test)} samples")
        
        # Scale features
        print("⚖️  Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train models
        print(f"🤖 Training {self.model_type.upper()} model...")
        
        if self.model_type == 'ensemble':
            y_lat_pred, y_lon_pred = self.train_ensemble_model(
                X_train_scaled, X_test_scaled, y_lat_train, y_lat_test, y_lon_train, y_lon_test
            )
        else:
            print(f"  → Training {self.model_type} models...")
            self.lat_model.fit(X_train_scaled, y_lat_train)
            self.lon_model.fit(X_train_scaled, y_lon_train)
            
            y_lat_pred = self.lat_model.predict(X_test_scaled)
            y_lon_pred = self.lon_model.predict(X_test_scaled)
        
        # Calculate metrics
        print("📈 Calculating performance metrics...")
        metrics = self.calculate_metrics(y_lat_test, y_lon_test, y_lat_pred, y_lon_pred)
        
        # Store results for export
        self.test_results = {
            'X_test': X_test,
            'y_lat_test': y_lat_test,
            'y_lon_test': y_lon_test,
            'y_lat_pred': y_lat_pred,
            'y_lon_pred': y_lon_pred,
            'test_indices': X_test.index
        }
        
        # Create results DataFrame
        self.create_results_dataframe()
        
        print("\n✅ Model training completed successfully!")
        print("\n📊 Performance Results:")
        print("=" * 50)
        print(f"Average Location Error: {metrics['Combined_Distance_Error_Meters']:.2f} meters")
        print(f"Latitude R² Score: {metrics['Latitude_R2']:.6f}")
        print(f"Longitude R² Score: {metrics['Longitude_R2']:.6f}")
        print(f"Latitude RMSE: {metrics['Latitude_RMSE']:.8f}")
        print(f"Longitude RMSE: {metrics['Longitude_RMSE']:.8f}")
        
        return metrics
    
    def calculate_metrics(self, y_lat_test, y_lon_test, y_lat_pred, y_lon_pred):
        """Calculate comprehensive evaluation metrics"""
        # Basic metrics
        lat_mse = mean_squared_error(y_lat_test, y_lat_pred)
        lon_mse = mean_squared_error(y_lon_test, y_lon_pred)
        lat_mae = mean_absolute_error(y_lat_test, y_lat_pred)
        lon_mae = mean_absolute_error(y_lon_test, y_lon_pred)
        lat_r2 = r2_score(y_lat_test, y_lat_pred)
        lon_r2 = r2_score(y_lon_test, y_lon_pred)
        
        # Root Mean Square Error
        lat_rmse = np.sqrt(lat_mse)
        lon_rmse = np.sqrt(lon_mse)
        
        # Distance error (in meters approximately)
        lat_error_m = lat_mae * 111000
        lon_error_m = lon_mae * 111000 * np.cos(np.radians(y_lat_test.mean()))
        
        # Combined distance error
        distance_error = np.sqrt((lat_error_m)**2 + (lon_error_m)**2)
        
        return {
            'Latitude_MSE': lat_mse,
            'Longitude_MSE': lon_mse,
            'Latitude_MAE': lat_mae,
            'Longitude_MAE': lon_mae,
            'Latitude_RMSE': lat_rmse,
            'Longitude_RMSE': lon_rmse,
            'Latitude_R2': lat_r2,
            'Longitude_R2': lon_r2,
            'Combined_Distance_Error_Meters': distance_error
        }
    
    def create_results_dataframe(self):
        """Create comprehensive results DataFrame for export"""
        test_results = self.test_results
        
        # Get original data for test indices
        original_data = self.df.loc[test_results['test_indices']]
        
        # Calculate errors
        lat_error = test_results['y_lat_test'] - test_results['y_lat_pred']
        lon_error = test_results['y_lon_test'] - test_results['y_lon_pred']
        
        # Calculate absolute errors
        lat_abs_error = np.abs(lat_error)
        lon_abs_error = np.abs(lon_error)
        
        # Calculate distance errors in meters
        lat_error_m = lat_abs_error * 111000
        lon_error_m = lon_abs_error * 111000 * np.cos(np.radians(test_results['y_lat_test']))
        distance_error_m = np.sqrt(lat_error_m**2 + lon_error_m**2)
        
        # Create comprehensive results DataFrame
        result_data = {
            'All_Cell_Id': original_data['All_Cell_Id'],
            'Actual_Latitude': test_results['y_lat_test'],
            'Actual_Longitude': test_results['y_lon_test'],
            'Predicted_Latitude': test_results['y_lat_pred'],
            'Predicted_Longitude': test_results['y_lon_pred'],
            'Latitude_Error': lat_error,
            'Longitude_Error': lon_error,
            'Latitude_Abs_Error': lat_abs_error,
            'Longitude_Abs_Error': lon_abs_error,
            'Distance_Error_Meters': distance_error_m
        }
        
        # Add ID column if it exists
        if 'ID' in original_data.columns:
            result_data['ID'] = original_data['ID']
        
        # Add neighbor columns if they exist
        neighbor_columns = ['Neighbor_RxLev_Band1', 'Neighbor_RxLev_Band2', 'Neighbor_RxLev_Band3',
                          'Neighbour_CellID_Band1', 'Neighbour_CellID_Band2', 'Neighbour_CellID_Band3']
        
        for col in neighbor_columns:
            if col in original_data.columns:
                result_data[col] = original_data[col]
        
        self.results_df = pd.DataFrame(result_data)
        
        # Sort by distance error (worst predictions first)
        self.results_df = self.results_df.sort_values('Distance_Error_Meters', ascending=False)
        
        return self.results_df
    
    def export_results_csv(self, filename_prefix="prediction_results"):
        """Export results to CSV format"""
        if self.results_df is None:
            print("❌ No results to export. Please train the model first.")
            return None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"{filename_prefix}_{self.model_type}_{timestamp}.csv"
        
        # Export main results
        self.results_df.to_csv(csv_filename, index=False)
        
        # Create summary statistics
        summary_stats = {
            'Metric': [
                'Model_Type',
                'Total_Test_Samples',
                'Mean_Distance_Error_Meters',
                'Median_Distance_Error_Meters',
                'Min_Distance_Error_Meters',
                'Max_Distance_Error_Meters',
                'Std_Distance_Error_Meters',
                '95th_Percentile_Distance_Error_Meters',
                'Mean_Latitude_Error',
                'Mean_Longitude_Error',
                'Number_of_Features_Used'
            ],
            'Value': [
                self.model_type,
                len(self.results_df),
                self.results_df['Distance_Error_Meters'].mean(),
                self.results_df['Distance_Error_Meters'].median(),
                self.results_df['Distance_Error_Meters'].min(),
                self.results_df['Distance_Error_Meters'].max(),
                self.results_df['Distance_Error_Meters'].std(),
                self.results_df['Distance_Error_Meters'].quantile(0.95),
                self.results_df['Latitude_Abs_Error'].mean(),
                self.results_df['Longitude_Abs_Error'].mean(),
                len(self.feature_columns)
            ]
        }
        
        summary_df = pd.DataFrame(summary_stats)
        summary_filename = f"summary_{self.model_type}_{timestamp}.csv"
        summary_df.to_csv(summary_filename, index=False)
        
        print(f"✅ Results exported successfully!")
        print(f"📄 Main results: {csv_filename}")
        print(f"📄 Summary statistics: {summary_filename}")
        
        return csv_filename, summary_filename

def get_user_input():
    """Get input from user for training"""
    print("🚀 Welcome to Interactive Cell Location Predictor!")
    print("=" * 55)
    
    # Get CSV file path
    while True:
        csv_file = input("\n📁 Enter the path to your CSV file: ").strip()
        
        if not csv_file:
            print("❌ Please enter a valid file path.")
            continue
        
        # Create predictor instance for validation
        temp_predictor = InteractiveCellLocationPredictor()
        is_valid, message = temp_predictor.validate_csv_file(csv_file)
        
        if is_valid:
            print(f"✅ {message}")
            break
        else:
            print(f"❌ {message}")
            continue
    
    # Get model type
    print("\n🤖 Choose model type:")
    print("1. Ensemble (Random Forest + Gradient Boost + Ridge) - Recommended")
    print("2. Random Forest")
    print("3. Gradient Boost")
    print("4. Ridge Regression")
    
    while True:
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            model_type = 'ensemble'
            break
        elif choice == '2':
            model_type = 'random_forest'
            break
        elif choice == '3':
            model_type = 'gradient_boost'
            break
        elif choice == '4':
            model_type = 'ridge'
            break
        else:
            print("❌ Please enter a valid choice (1-4).")
    
    # Get output filename prefix
    output_prefix = input("\n📝 Enter output filename prefix (or press Enter for default): ").strip()
    if not output_prefix:
        output_prefix = "cell_prediction_results"
    
    return csv_file, model_type, output_prefix

def main():
    """Main function to run the interactive predictor"""
    try:
        # Get user input
        csv_file, model_type, output_prefix = get_user_input()
        
        print(f"\n🔧 Configuration:")
        print(f"   📁 Data file: {csv_file}")
        print(f"   🤖 Model type: {model_type}")
        print(f"   📝 Output prefix: {output_prefix}")
        
        # Initialize predictor
        print(f"\n🚀 Initializing {model_type} predictor...")
        predictor = InteractiveCellLocationPredictor(model_type=model_type)
        
        # Load data
        print("\n📊 Loading data...")
        if not predictor.load_data(csv_file):
            print("❌ Failed to load data. Exiting.")
            return
        
        # Train model
        metrics = predictor.train_model()
        
        # Export results
        print("\n💾 Exporting results to CSV...")
        csv_files = predictor.export_results_csv(output_prefix)
        
        if csv_files:
            print(f"\n🎉 Process completed successfully!")
            print(f"\n📊 Final Summary:")
            print(f"   • Model accuracy: {metrics['Combined_Distance_Error_Meters']:.2f} meters average error")
            print(f"   • Latitude R²: {metrics['Latitude_R2']:.4f}")
            print(f"   • Longitude R²: {metrics['Longitude_R2']:.4f}")
            print(f"   • Test samples: {len(predictor.results_df)}")
            
            # Performance assessment
            error = metrics['Combined_Distance_Error_Meters']
            if error < 100:
                print(f"   🎯 Excellent accuracy!")
            elif error < 500:
                print(f"   ✅ Good accuracy!")
            elif error < 1000:
                print(f"   ⚠️  Moderate accuracy - consider more data")
            else:
                print(f"   ⚠️  Low accuracy - needs improvement")
            
            print(f"\n📁 Output files created:")
            print(f"   • {csv_files[0]} (detailed results)")
            print(f"   • {csv_files[1]} (summary statistics)")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user.")
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        print("Please check your data file and try again.")

if __name__ == "__main__":
    main()

# Example usage for batch processing
def batch_process_multiple_files(file_list, model_type='ensemble'):
    """Process multiple CSV files in batch"""
    results_summary = []
    
    for csv_file in file_list:
        print(f"\n{'='*60}")
        print(f"Processing: {csv_file}")
        print(f"{'='*60}")
        
        predictor = InteractiveCellLocationPredictor(model_type=model_type)
        
        if predictor.load_data(csv_file):
            metrics = predictor.train_model()
            csv_files = predictor.export_results_csv(f"batch_{os.path.basename(csv_file).split('.')[0]}")
            
            results_summary.append({
                'File': csv_file,
                'Model': model_type,
                'Distance_Error_Meters': metrics['Combined_Distance_Error_Meters'],
                'Latitude_R2': metrics['Latitude_R2'],
                'Longitude_R2': metrics['Longitude_R2'],
                'Test_Samples': len(predictor.results_df),
                'Output_Files': csv_files
            })
    
    # Export batch summary
    if results_summary:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_summary_df = pd.DataFrame(results_summary)
        batch_summary_file = f"batch_processing_summary_{timestamp}.csv"
        batch_summary_df.to_csv(batch_summary_file, index=False)
        print(f"\n📊 Batch processing summary saved to: {batch_summary_file}")
    
    return results_summary

# Uncomment the line below to run the interactive version
# main()