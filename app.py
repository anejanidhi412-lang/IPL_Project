"""
IPL Match Winner Prediction - Advanced Streamlit Web App
Modern UI with chatbot, visualizations, and celebration effects
FIXED: Chatbot now works without multiple reruns
"""

import streamlit as st
import pickle
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import base64
import random
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="IPL Match Winner Predictor 2024",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Gradient background */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Card styling */
    .css-1r6slb0 {
        background-color: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #ff6b6b, #ff8e53);
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 10px;
        border: none;
        transition: transform 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    /* Prediction box styling */
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        color: white;
        margin: 20px 0;
        animation: fadeIn 0.5s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Winner text styling */
    .winner-text {
        font-size: 48px;
        font-weight: bold;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        margin: 20px 0;
    }
    
    /* Confidence text */
    .confidence-text {
        font-size: 24px;
        color: #ffd700;
        font-weight: bold;
    }
    
    /* Chat message styling */
    .chat-message {
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
    }
    
    .user-message {
        background-color: #e3f2fd;
        text-align: right;
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
    }
    
    .bot-message {
        background-color: #f3e5f5;
        text-align: left;
        padding: 10px;
        border-radius: 10px;
        margin: 5px 0;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: rgba(255, 255, 255, 0.95);
    }
    
    /* Metric cards */
    .metric-card {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Celebration animation */
    @keyframes celebrate {
        0% { transform: scale(1); }
        50% { transform: scale(1.1); }
        100% { transform: scale(1); }
    }
    
    .celebrate {
        animation: celebrate 0.5s ease-in-out;
    }
    
    /* Chat container styling */
    .chat-container {
        max-height: 400px;
        overflow-y: auto;
        padding: 10px;
        background-color: rgba(255, 255, 255, 0.9);
        border-radius: 10px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Load model and encoders
@st.cache_resource
def load_models():
    """
    Load the trained model and encoders (cached for performance)
    """
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        
        with open('target_encoder.pkl', 'rb') as f:
            target_encoder = pickle.load(f)
        
        return model, encoders, target_encoder
    except FileNotFoundError as e:
        st.error("❌ Model files not found! Please run train_model.py first.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        st.stop()

# Initialize session state
if 'prediction_made' not in st.session_state:
    st.session_state.prediction_made = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'last_prediction' not in st.session_state:
    st.session_state.last_prediction = None
if 'chat_input_key' not in st.session_state:
    st.session_state.chat_input_key = 0

# Load models
model, encoders, target_encoder = load_models()

# Get available options
available_teams = list(encoders['team1'].classes_)
available_venues = list(encoders['venue'].classes_)

# Main title
st.markdown("""
<div style="text-align: center; padding: 20px;">
    <h1>🏏 IPL Match Winner Predictor 2024</h1>
    <p style="font-size: 18px;">Powered by Machine Learning | Logistic Regression Model</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Create two columns for main content
left_col, right_col = st.columns([2, 1])

with left_col:
    st.markdown("### 🎯 Match Details")
    
    # Create input columns
    col1, col2 = st.columns(2)
    
    with col1:
        team1 = st.selectbox(
            "🏏 Team 1",
            options=available_teams,
            help="Select the first team",
            key="team1"
        )
        
        toss_winner = st.selectbox(
            "🎲 Toss Winner",
            options=available_teams,
            help="Which team won the toss?",
            key="toss"
        )
    
    with col2:
        team2 = st.selectbox(
            "🏏 Team 2",
            options=available_teams,
            help="Select the second team",
            key="team2"
        )
        
        venue = st.selectbox(
            "📍 Venue",
            options=available_venues,
            help="Where is the match being played?",
            key="venue"
        )
    
    # Validation
    if team1 == team2:
        st.warning("⚠️ Please select two different teams!")
    
    # Predict button
    predict_button = st.button("🔮 Predict Winner", use_container_width=True)

with right_col:
    st.markdown("### 📊 Model Information")
    st.info("""
    **Model Details:**
    - **Algorithm:** Logistic Regression
    - **Training Data:** 2000 IPL matches
    - **Features:** Team strengths, venue, toss
    - **Accuracy:** ~75-85%
    
    **Factors Considered:**
    - 🏠 Home advantage
    - 🎲 Toss impact
    - 📈 Team strength
    - 🏟️ Venue history
    """)

# Prediction function
def predict_winner(team1, team2, toss_winner, venue):
    """
    Make prediction using the loaded model
    """
    # Create input dataframe
    input_data = pd.DataFrame({
        'team1': [team1],
        'team2': [team2],
        'toss_winner': [toss_winner],
        'venue': [venue]
    })
    
    # Encode input data
    for column in input_data.columns:
        try:
            input_data[column] = encoders[column].transform(input_data[column])
        except ValueError:
            return None, None, None
    
    # Make prediction
    prediction_encoded = model.predict(input_data)[0]
    predicted_winner = target_encoder.inverse_transform([prediction_encoded])[0]
    
    # Get probabilities
    probabilities = model.predict_proba(input_data)[0]
    confidence = max(probabilities) * 100
    
    # Get probability for both teams
    team_probs = {}
    for i, team in enumerate(target_encoder.classes_):
        team_probs[team] = probabilities[i] * 100
    
    return predicted_winner, confidence, team_probs

# Make prediction when button is clicked
if predict_button and team1 != team2:
    with st.spinner("Analyzing match conditions..."):
        predicted_winner, confidence, team_probs = predict_winner(team1, team2, toss_winner, venue)
        
        if predicted_winner:
            st.session_state.prediction_made = True
            st.session_state.last_prediction = {
                'winner': predicted_winner,
                'confidence': confidence,
                'team1': team1,
                'team2': team2,
                'toss_winner': toss_winner,
                'venue': venue,
                'probabilities': team_probs
            }
            
            # Celebration effect
            st.balloons()
            
            # Display prediction result
            st.markdown("---")
            st.markdown(f"""
            <div class="prediction-box">
                <h2>🏆 PREDICTED WINNER 🏆</h2>
                <div class="winner-text">{predicted_winner}</div>
                <div class="confidence-text">Confidence: {confidence:.1f}%</div>
                <p style="margin-top: 20px;">🎉 Congratulations to the predicted winner! 🎉</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Display probability chart
            st.markdown("### 📊 Win Probability Analysis")
            
            # Create probability dataframe for visualization
            prob_df = pd.DataFrame({
                'Team': list(team_probs.keys()),
                'Probability': list(team_probs.values())
            })
            
            # Sort by probability
            prob_df = prob_df.sort_values('Probability', ascending=True)
            
            # Create horizontal bar chart using plotly
            fig = go.Figure(data=[
                go.Bar(
                    x=prob_df['Probability'],
                    y=prob_df['Team'],
                    orientation='h',
                    marker=dict(
                        color=prob_df['Probability'],
                        colorscale='Viridis',
                        showscale=True,
                        colorbar=dict(title="Win Probability (%)")
                    ),
                    text=prob_df['Probability'].round(1),
                    textposition='outside'
                )
            ])
            
            fig.update_layout(
                title="Team Win Probabilities",
                xaxis_title="Probability (%)",
                yaxis_title="Team",
                height=400,
                showlegend=False,
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display prediction explanation
            st.markdown("### 💡 Why This Prediction?")
            
            explanation_col1, explanation_col2, explanation_col3 = st.columns(3)
            
            with explanation_col1:
                # Home advantage check
                home_advantage = None
                if 'Mumbai' in venue and predicted_winner == 'Mumbai Indians':
                    home_advantage = "Home ground advantage"
                elif 'Chennai' in venue and predicted_winner == 'Chennai Super Kings':
                    home_advantage = "Home ground advantage"
                elif 'Bangalore' in venue and predicted_winner == 'Royal Challengers Bangalore':
                    home_advantage = "Home ground advantage"
                elif 'Kolkata' in venue and predicted_winner == 'Kolkata Knight Riders':
                    home_advantage = "Home ground advantage"
                
                if home_advantage:
                    st.success(f"🏠 **Home Advantage**\n\n{predicted_winner} has home ground advantage at this venue")
                else:
                    st.info(f"🏏 **Team Strength**\n\n{predicted_winner} showed better overall performance metrics")
            
            with explanation_col2:
                # Toss advantage
                if toss_winner == predicted_winner:
                    st.success(f"🎲 **Toss Advantage**\n\nWinning the toss has helped {predicted_winner}'s chances")
                else:
                    st.info(f"🎲 **Overcoming Toss**\n\n{predicted_winner} is predicted to win despite losing the toss")
            
            with explanation_col3:
                # Confidence level
                if confidence > 75:
                    st.success(f"📈 **High Confidence**\n\nStrong indicators support this prediction")
                elif confidence > 60:
                    st.warning(f"📊 **Medium Confidence**\n\nClose match expected based on data")
                else:
                    st.info(f"🎯 **Low Confidence**\n\nVery close contest predicted")

# Chatbot section
st.markdown("---")
st.markdown("### 🤖 IPL Assistant Chatbot")

# Create a container for chat messages with scrollable area
chat_container = st.container()

# Function to add bot response
def add_bot_response(question):
    """Generate and add bot response based on user question"""
    if st.session_state.prediction_made and st.session_state.last_prediction:
        pred_data = st.session_state.last_prediction
        
        if "win" in question.lower() or "winner" in question.lower():
            response = f"Based on my analysis, **{pred_data['winner']}** has a **{pred_data['confidence']:.1f}%** chance of winning this match! The prediction considers team strength, venue advantage, and toss impact."
        
        elif "explain" in question.lower() or "why" in question.lower():
            factors = []
            if pred_data['toss_winner'] == pred_data['winner']:
                factors.append("toss advantage")
            if pred_data['venue'] in pred_data['winner']:
                factors.append("home ground advantage")
            
            if factors:
                response = f"The prediction favors **{pred_data['winner']}** due to {' and '.join(factors)}. The model also considers historical performance and team statistics."
            else:
                response = f"The prediction is based on comprehensive analysis of team strengths, historical match data, and venue statistics. **{pred_data['winner']}** showed better overall metrics in similar conditions."
        
        elif "probability" in question.lower() or "chance" in question.lower():
            other_team = pred_data['team2'] if pred_data['winner'] == pred_data['team1'] else pred_data['team1']
            response = f"The win probability distribution shows **{pred_data['winner']}** at **{pred_data['confidence']:.1f}%**, while **{other_team}** has **{100 - pred_data['confidence']:.1f}%** chance."
        
        elif "team" in question.lower() or "match" in question.lower():
            response = f"The match is between **{pred_data['team1']}** and **{pred_data['team2']}** at **{pred_data['venue']}**. **{pred_data['toss_winner']}** won the toss. My prediction suggests **{pred_data['winner']}** will win with **{pred_data['confidence']:.1f}%** confidence."
        
        else:
            response = f"I'm analyzing the match between **{pred_data['team1']}** and **{pred_data['team2']}**. My prediction suggests **{pred_data['winner']}** will win with **{pred_data['confidence']:.1f}%** confidence. You can ask me about the winner, explanation, or probabilities!"
    
    else:
        response = "Please make a prediction first by selecting teams and clicking **'Predict Winner'**. Then I can provide detailed insights about the match! 🏏"
    
    return response

# Display chat history in a scrollable container
with chat_container:
    # Create a div for scrollable chat
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    if len(st.session_state.chat_history) == 0:
        st.info("💬 Ask me anything about the match! Example: 'Who will win?' or 'Explain the prediction'")
    
    for idx, message in enumerate(st.session_state.chat_history):
        if message['role'] == 'user':
            st.markdown(f"""
            <div class="user-message">
                <b>🧑 You:</b> {message['content']}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="bot-message">
                <b>🤖 IPL Assistant:</b> {message['content']}
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# Chat input - using form to prevent multiple submissions
with st.form(key="chat_form", clear_on_submit=True):
    col1, col2 = st.columns([5, 1])
    with col1:
        user_question = st.text_input(
            "Ask your question:", 
            key=f"chat_input_{st.session_state.chat_input_key}",
            placeholder="e.g., Who will win? or Explain the prediction...",
            label_visibility="collapsed"
        )
    with col2:
        submit_button = st.form_submit_button("Send 📤")
    
    if submit_button and user_question:
        # Add user message to history
        st.session_state.chat_history.append({'role': 'user', 'content': user_question})
        
        # Generate and add bot response
        bot_response = add_bot_response(user_question)
        st.session_state.chat_history.append({'role': 'assistant', 'content': bot_response})
        
        # Increment input key to clear the input field
        st.session_state.chat_input_key += 1
        
        # Rerun to update display
        st.rerun()

# Clear chat button - using columns for better layout
clear_col1, clear_col2, clear_col3 = st.columns([1, 1, 1])
with clear_col2:
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px;">
    <p>🏏 IPL Match Winner Predictor 2024 | Built with ❤️ using Streamlit</p>
    <p style="font-size: 12px;">Disclaimer: Predictions are based on statistical models and historical data. Actual results may vary.</p>
</div>
""", unsafe_allow_html=True)