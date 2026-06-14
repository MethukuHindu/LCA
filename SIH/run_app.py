"""
Simple script to run the Flask application with proper error handling
"""
import os
import sys

def check_required_files():
    """Check if all required files exist"""
    required_files = [
        'materials_dataset.csv',
        'lca_lstm_model.pt', 
        'scaler.pkl',
        'features.pkl'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    return missing_files

def main():
    print("🔍 Checking required files...")
    missing_files = check_required_files()
    
    if missing_files:
        print("❌ Missing required files:")
        for file in missing_files:
            print(f"   - {file}")
        print("\n💡 Please run your ML training script first to generate these files.")
        print("   The training script should create:")
        print("   - materials_dataset.csv (from your dataset)")
        print("   - lca_lstm_model.pt (trained LSTM model)")
        print("   - scaler.pkl (fitted scaler)")
        print("   - features.pkl (feature names)")
        sys.exit(1)
    
    print("✅ All required files found!")
    print("🚀 Starting LCA Impact Analyzer...")
    
    # Import and run the Flask app
    from app import app, load_model_and_data
    
    success, message = load_model_and_data()
    
    if success:
        print(f"✅ {message}")
        print("🌐 Flask server starting...")
        print("🔗 Open your browser to: http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print(f"❌ {message}")
        sys.exit(1)

if __name__ == '__main__':
    main()