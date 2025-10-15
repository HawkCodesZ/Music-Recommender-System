"""
Quick Start Script
Run this to verify your environment setup and test basic functionality.
"""

import sys
import os

print("=" * 70)
print("Music Recommendation System - Quick Start")
print("=" * 70)
print()

# Check Python version
print(f"✓ Python version: {sys.version}")
print()

# Check required libraries
print("Checking required libraries...")
required_libs = {
    'numpy': 'NumPy',
    'pandas': 'Pandas',
    'tensorflow': 'TensorFlow',
    'librosa': 'Librosa',
    'sklearn': 'Scikit-learn',
    'matplotlib': 'Matplotlib',
}

missing_libs = []
for lib, name in required_libs.items():
    try:
        __import__(lib)
        print(f"  ✓ {name}")
    except ImportError:
        print(f"  ✗ {name} - NOT INSTALLED")
        missing_libs.append(name)

print()

if missing_libs:
    print(f"⚠ Missing libraries: {', '.join(missing_libs)}")
    print("Please run: pip install -r requirements.txt")
    print()
else:
    print("✓ All required libraries are installed!")
    print()

# Check project structure
print("Checking project structure...")
required_dirs = [
    'src',
    'utils',
    'data',
    'models',
    'config',
    'notebooks'
]

for dir_name in required_dirs:
    if os.path.exists(dir_name):
        print(f"  ✓ {dir_name}/")
    else:
        print(f"  ✗ {dir_name}/ - MISSING")

print()

# Check for Spotify credentials
creds_path = 'config/spotify_credentials.json'
if os.path.exists(creds_path):
    import json
    with open(creds_path, 'r') as f:
        creds = json.load(f)
    
    if 'YOUR_' in creds.get('client_id', ''):
        print("⚠ Spotify credentials not configured yet")
        print("  Please edit config/spotify_credentials.json")
    else:
        print("✓ Spotify credentials configured")
else:
    print("⚠ Spotify credentials file not found")

print()

# Test basic imports
print("Testing project modules...")
try:
    from src.audio_processor import AudioProcessor
    print("  ✓ AudioProcessor")
except Exception as e:
    print(f"  ✗ AudioProcessor - {str(e)}")

try:
    from src.vae_model import VAEModel
    print("  ✓ VAEModel")
except Exception as e:
    print(f"  ✗ VAEModel - {str(e)}")

try:
    from src.recommender import MusicRecommender
    print("  ✓ MusicRecommender")
except Exception as e:
    print(f"  ✗ MusicRecommender - {str(e)}")

print()
print("=" * 70)
print("Setup check complete!")
print("=" * 70)
print()
print("Next steps:")
print("1. Configure Spotify API credentials in config/spotify_credentials.json")
print("2. Run data collection: python -m src.data_collector")
print("3. Train the model: see notebooks/Main_Demonstration.ipynb")
print("4. Generate recommendations!")
print()
