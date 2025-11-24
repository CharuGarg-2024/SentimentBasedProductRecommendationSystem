from flask import Flask, render_template, request, jsonify
from model import load_models, get_sentiment_recommendations
import os

app = Flask(__name__)

# Attempt to load models immediately. If this fails, the app still starts, 
# but the endpoint will return an error until the files are corrected.
models_ready = load_models()

@app.route('/')
def index():
    """Renders the main HTML interface."""
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    """
    API endpoint to generate product recommendations based on username.
    """
    global models_ready
    
    if not models_ready:
        # Retry loading models if they weren't ready initially
        models_ready = load_models() 
        if not models_ready:
             return jsonify({
                "success": False, 
                "message": "Model/Data files not found. Please check 'model.py' for required file names."
            }), 500

    data = request.json
    username = data.get('username', '').strip()

    if not username:
        return jsonify({
            "success": False,
            "message": "Please enter a valid username."
        }), 400

    try:
        # Call the core recommendation function from model.py
        recommendations = get_sentiment_recommendations(username)
        
        if isinstance(recommendations, dict) and 'error' in recommendations:
             return jsonify({
                "success": False,
                "message": recommendations['error']
            }), 500

        return jsonify({
            "success": True,
            "username": username,
            "recommendations": recommendations,
            "message": f"Found {len(recommendations)} recommendations for {username}."
        })

    except Exception as e:
        print(f"An unexpected error occurred during recommendation: {e}")
        return jsonify({
            "success": False,
            "message": "An internal error occurred during processing."
        }), 500

@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

if __name__ == '__main__':
    # Use environment variable for port (required for Heroku deployment)
    port = int(os.environ.get('PORT', 5000))
    # In a production environment like Heroku, set debug=False
    app.run(debug=True, host='0.0.0.0', port=port)