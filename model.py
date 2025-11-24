import pickle
import re
import string
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem.wordnet import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk.corpus import stopwords
from time import sleep
import os

# --- NLTK Downloads (Required for Preprocessing) ---
# Ensure these downloads happen only once, during model loading
def initialize_nltk():
    """
    Guarantees all necessary NLTK corpora are downloaded.
    This simplified approach avoids LookupError issues by directly calling 
    nltk.download(), which handles checking if the files already exist.
    """
    print("--- Initializing NLTK Resources (Ensuring Download) ---")
    
    # List of required NLTK packages for your model's preprocessing logic
    required_packages = [
        'stopwords', 
        'punkt', 
        'averaged_perceptron_tagger', 
        'wordnet', 
        'omw-1.4' # Dependency for wordnet
    ]
    
    for package in required_packages:
        print(f"Checking/Downloading NLTK resource: '{package}'...")
        # Download silently; NLTK will skip if already present.
        nltk.download(package, quiet=True)
            
    print("NLTK initialization complete.")


# --- CONFIGURATION (Mapped to your provided files) ---
SENTIMENT_MODEL_FILE = 'xgboost_mdl.pkl' 
TFIDF_VECTORIZER_FILE = 'features.pkl' 
RECOMMENDATION_MATRIX_FILE = 'user_final_rating.pkl' 
CLEANED_DATA_FILE = 'data.pkl' # Now correctly loads raw review data with 'Review' column

# --- Global Variables for loaded objects ---
sentiment_model = None
tfidf_vectorizer = None
user_final_rating = None
cleaned_data = None
is_loaded = False
lemmatizer = None
stop_words = None

# --- Preprocessing Utility Functions (Retained for other uses, but bypassed in core function) ---

def get_wordnet_pos(tag):
    """function to get the pos tag to derive the lemma form"""
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def remove_stopword(text):
    """function to remove the stop words from the text"""
    global stop_words
    if stop_words is None:
        stop_words = set(stopwords.words('english'))
        
    words = [word for word in text.split() if word.isalpha()
             and word not in stop_words]
    return " ".join(words)

def lemma_text(text):
    """function to derive the base lemma form of the text using the pos tag"""
    global lemmatizer
    if lemmatizer is None:
        lemmatizer = WordNetLemmatizer()

    # Apply stop-word removal before tokenization/pos-tagging
    clean_text = remove_stopword(text)
    
    word_pos_tags = nltk.pos_tag(word_tokenize(clean_text)) # Get position tags
    # Map the position tag and lemmatize the word/token
    words = [lemmatizer.lemmatize(tag[0], get_wordnet_pos(tag[1])) 
             for idx, tag in enumerate(word_pos_tags)]
    return " ".join(words)

def preprocess_text(text):
    """function to preprocess the text before it's sent to ML model"""
    if not isinstance(text, str):
        return ""

    # cleaning the review text (lower, removing punctuation, numericals, whitespaces)
    text = text.lower().strip()
    text = re.sub("\[\s*\w*\s*\]", "", text)
    dictionary = "abc".maketrans('', '', string.punctuation)
    text = text.translate(dictionary)
    text = re.sub("\S*\d\S*", "", text) # Remove words containing digits

    # remove stop-words and convert it to lemma
    text = lemma_text(text)
    return text

# --- Model Loading ---

def load_models():
    """Loads all necessary pickled models and data into memory."""
    global sentiment_model, tfidf_vectorizer, user_final_rating, cleaned_data, is_loaded
    if is_loaded:
        return True

    initialize_nltk()
    print("--- Loading Models and Recommendation Data ---")
    
    try:
        # Load Sentiment Model (xgboost_mdl.pkl)
        with open(SENTIMENT_MODEL_FILE, 'rb') as f:
            sentiment_model = pickle.load(f)
        print(f"Successfully loaded {SENTIMENT_MODEL_FILE}")

        # Load TFIDF Vectorizer (features.pkl)
        with open(TFIDF_VECTORIZER_FILE, 'rb') as f:
            tfidf_vectorizer = pickle.load(f)
        print(f"Successfully loaded {TFIDF_VECTORIZER_FILE}")

        # CRITICAL VALIDATION: Check if models have expected methods
        if not callable(getattr(sentiment_model, 'predict', None)):
            raise TypeError(f"The object loaded from {SENTIMENT_MODEL_FILE} is missing the required '.predict()' method. Check if the pickled object is correct.")
        
        # This validation will now explicitly fail if the type is wrong
        if not callable(getattr(tfidf_vectorizer, 'transform', None)):
            raise TypeError(f"The object loaded from {TFIDF_VECTORIZER_FILE} is missing the required '.transform()' method. Loaded type: {type(tfidf_vectorizer).__name__}. Ensure you pickled the TfidfVectorizer object itself.")


        # Load Recommendation Matrix (user_final_rating.pkl)
        with open(RECOMMENDATION_MATRIX_FILE, 'rb') as f:
            user_final_rating = pickle.load(f)
        print(f"Successfully loaded {RECOMMENDATION_MATRIX_FILE}")

        # Load Cleaned Data (data.pkl)
        with open(CLEANED_DATA_FILE, 'rb') as f:
            cleaned_data = pickle.load(f)
        print(f"Successfully loaded {CLEANED_DATA_FILE} (Raw Reviews/Product Data)")

        # CRITICAL CHECK: Ensure data types are correct
        if not isinstance(user_final_rating, pd.DataFrame):
            print("ERROR: Loaded user_final_rating is not a Pandas DataFrame.")
            is_loaded = False
            return False
        if not isinstance(cleaned_data, pd.DataFrame):
             print("ERROR: Loaded cleaned_data is not a Pandas DataFrame.")
             is_loaded = False
             return False

        # CRITICAL COLUMN CHECK
        required_cols = ['id', 'name', 'Review']
        if not all(col in cleaned_data.columns for col in required_cols):
            print(f"ERROR: '{CLEANED_DATA_FILE}' (data.pkl) must contain columns: {required_cols}.")
            print(f"Actual columns found: {list(cleaned_data.columns)}")
            is_loaded = False
            return False


        is_loaded = True
        return True

    except FileNotFoundError as e:
        print(f"ERROR: Deployment file not found: {e}. Please ensure the four pickled files are in the same directory.")
        return False
    except Exception as e:
        print(f"ERROR during model loading: {e}")
        return False


# --- Core Recommendation Function (Refactored from getSentimentRecommendations) ---

def get_sentiment_recommendations(username, N_CF=20, N_FINAL=5):
    """
    Generates N_FINAL product recommendations for a given user using the two-step
    (Collaborative Filtering + Sentiment Filtering) approach.
    """
    if not is_loaded:
        load_models()
    
    if user_final_rating is None or cleaned_data is None or sentiment_model is None or tfidf_vectorizer is None:
        return {"error": "Model files are not loaded correctly. Check server logs."}

    # Normalize username for lookup (important for case-insensitivity)
    username_key = str(username).lower().strip() 
    
    try:
        # Check if the user exists in the rating matrix index
        if username_key not in user_final_rating.index:
            
            # ** NEW USER FALLBACK **
            print(f"DIAGNOSTIC: User '{username}' (key: '{username_key}') NOT FOUND in recommendation matrix. Returning popular defaults.")
            
            # Placeholder list for new/unrecognized users
            popular_products = [
                f"Popular Item 1: Best Seller in Category A",
                f"Popular Item 2: Top Rated General Product",
                f"Popular Item 3: Trending Item of the Week",
                f"Popular Item 4: Highly Reviewed Product",
                f"Popular Item 5: General Utility Item"
            ]
            return popular_products[:N_FINAL]
            
        # 2. EXISTING USER: Execute the two-step filtering
        
        print(f"DIAGNOSTIC: User '{username}' (key: '{username_key}') FOUND. Starting Two-Step Filtering.")

        # Step 1: Get the top N_CF recommendations from Collaborative Filtering
        # Raw product IDs (SKUs)
        raw_recommendations = list(
            user_final_rating.loc[username_key].sort_values(ascending=False)[:N_CF].index
        )

        # Step 2: Filter the raw CF recommendations using the Sentiment Model
        
        # Filter the cleaned data to include only the recommended products
        filtered_data = cleaned_data[cleaned_data['id'].isin(raw_recommendations)].copy() # Use .copy() to avoid SettingWithCopyWarning
        
        # --- Sentiment Prediction and Filtering ---
        
        # FIX: Treating 'Review' column as the pre-cleaned text for prediction, as requested.
        print("DIAGNOSTIC: Using 'Review' column directly as pre-cleaned text for prediction.")
        
        # ** NEW DIAGNOSTIC PRINT **
        # This print statement shows the object type right before .transform() is called.
        print(f"DIAGNOSTIC: Type of tfidf_vectorizer is: {type(tfidf_vectorizer).__name__}")
        
        # 1. Transform the review text using the saved TFIDF vectorizer
        X = tfidf_vectorizer.transform(filtered_data["Review"].values.astype(str))
        
        # 2. Predict sentiment using the saved model
        filtered_data["predicted_sentiment"] = sentiment_model.predict(X)
        
        # 3. Calculate positive sentiment percentage per product
        temp = filtered_data[['id', 'predicted_sentiment']]
        temp_grouped = temp.groupby('id', as_index=False).agg(
            total_review_count=('predicted_sentiment', 'count'),
            pos_review_count=('predicted_sentiment', lambda x: (x == 1).sum())
        )
        
        temp_grouped['pos_sentiment_percent'] = np.round(
            temp_grouped["pos_review_count"] / temp_grouped["total_review_count"] * 100, 2
        )
        
        # 4. Sort and select the top 5
        sorted_products = temp_grouped.sort_values(
            'pos_sentiment_percent', ascending=False)[:N_FINAL]

        # Step 3: Map the final product IDs to names and format the output
        
        # CRITICAL FIX: Only use the available 'id' and 'name' columns for the merge.
        final_recommendations_df = pd.merge(
            cleaned_data[['id', 'name']].drop_duplicates(subset=['id']), 
            sorted_products, 
            on="id", 
            how="inner"
        ).sort_values(
            ['pos_sentiment_percent', 'name'], ascending=[False, True]
        ).head(N_FINAL)

        # Format the DataFrame output into a simple list of strings for Flask
        recommendations = []
        for index, row in final_recommendations_df.iterrows():
            name = row['name']
            percent = row['pos_sentiment_percent']
            
            # Simplified output since brand/manufacturer are not available
            recommendations.append(
                f"{name} - {percent}% Positive Sentiment"
            )
        
        print(f"Successfully generated {len(recommendations)} recommendations for existing user: {username}")
        
        return recommendations
    
    except Exception as e:
        print(f"An unexpected error occurred during recommendation calculation: {e}")
        # Log columns for debugging lookup issues
        if user_final_rating is not None and cleaned_data is not None:
             print(f"User Index Type: {user_final_rating.index.dtype}. Cleaned Data Columns: {list(cleaned_data.columns)}")
        return {"error": f"An internal error occurred: {e}"}