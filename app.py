from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pandas as pd
from fuzzy_engine import FuzzyRecommender
import os
import traceback
app = Flask(__name__, template_folder='templates')
app.config['JSON_SORT_KEYS'] = False

# Enable CORS for all routes
CORS(app)

# Initialize fuzzy recommender
try:
    fuzzy_rec = FuzzyRecommender()
    print("✓ Fuzzy recommender initialized successfully")
    print(f"✓ Loaded {len(fuzzy_rec.hostels)} hostels from dataset")
except Exception as e:
    print(f"✗ Error initializing fuzzy recommender: {e}")
    fuzzy_rec = None


@app.route('/')
def index():
    """Render main UI"""
    return render_template('index.html')


@app.route('/api/dataset', methods=['GET'])
def get_dataset():
    """Return raw hostel dataset"""
    try:
        if not fuzzy_rec:
            return jsonify({'success': False, 'error': 'Recommender not initialized'}), 500

        return jsonify({
            'success': True,
            'count': len(fuzzy_rec.hostels),
            'hostels': fuzzy_rec.hostels
        })
    except Exception as e:
        print(f"Error in /api/dataset: {e}")
        print(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/hostels', methods=['POST'])
def rank_hostels():
    """Rank hostels based on fuzzy preferences"""
    try:
        if not fuzzy_rec:
            return jsonify({'success': False, 'error': 'Recommender not initialized'}), 500

        data = request.get_json()

        if not data:
            return jsonify({'success': False, 'error': 'No JSON data provided'}), 400

        # Validate input
        required_fields = ['type', 'budget', 'maxDist', 'minSafety', 'minClean',
                           'socialImportance', 'wifiImportance', 'breakfast', 'station']
        missing = [f for f in required_fields if f not in data]
        if missing:
            return jsonify({'success': False, 'error': f'Missing fields: {missing}'}), 400

        # Validate traveler type
        if data['type'] not in ['backpacker', 'social', 'safety_first']:
            return jsonify({'success': False, 'error': f'Invalid traveler type: {data["type"]}'}), 400

        print(f"\n🔍 Processing recommendation request:")
        print(f"  Type: {data['type']}")
        print(f"  Budget: €{data['budget']}")
        print(f"  Max Distance: {data['maxDist']}km")
        print(f"  Social Importance: {data['socialImportance']}/10")
        print(f"  WiFi Importance: {data['wifiImportance']}/10")

        # Get recommendations
        ranked_hostels = fuzzy_rec.recommend(
            traveler_type=data['type'],
            budget=float(data['budget']),
            max_distance=float(data['maxDist']),
            min_safety=float(data['minSafety']),
            min_cleanliness=float(data['minClean']),
            social_importance=float(data['socialImportance']),
            wifi_importance=float(data['wifiImportance']),
            wants_breakfast=bool(data['breakfast']),
            wants_station=bool(data['station'])
        )

        print(f"  ✓ Returned {len(ranked_hostels)} hostels")

        return jsonify({
            'success': True,
            'count': len(ranked_hostels),
            'hostels': ranked_hostels
        })

    except Exception as e:
        print(f"\n✗ Error in /api/hostels: {e}")
        print(traceback.format_exc())
        return jsonify({'success': False, 'error': str(e)}), 500


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({'success': False, 'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors"""
    return jsonify({'success': False, 'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("🏨 Hostel Hunter - Fuzzy Recommender System")
    print("=" * 50)
    print(f"📁 Working directory: {os.getcwd()}")
    print(f"📂 CSV path: {os.path.abspath('data/bern_hostel_complete_dataset.csv')}")
    print(f"📂 CSV exists: {os.path.exists('data/bern_hostel_complete_dataset.csv')}")
    print("=" * 50)
    print("🚀 Starting Flask server on http://localhost:5000")
    print("=" * 50 + "\n")

    app.run(debug=True, port=5000, use_reloader=False)
