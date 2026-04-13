"""
IPL Match Winner Prediction - Model Testing with Detailed Analysis
"""

import pickle
import numpy as np
import pandas as pd
from datetime import datetime

def load_model_and_encoders():
    """
    Load the trained model and encoders
    """
    print("🏏 Loading model and encoders...")
    print("-" * 40)
    
    # Load model
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("✓ Model loaded")
    
    # Load feature encoders
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    print("✓ Feature encoders loaded")
    
    # Load target encoder
    with open('target_encoder.pkl', 'rb') as f:
        target_encoder = pickle.load(f)
    print("✓ Target encoder loaded")
    
    print("\n✅ All components loaded successfully!")
    
    return model, encoders, target_encoder

def predict_match(model, encoders, target_encoder, team1, team2, toss_winner, venue):
    """
    Predict match winner with probability analysis
    """
    # Create input dataframe
    input_data = pd.DataFrame({
        'team1': [team1],
        'team2': [team2],
        'toss_winner': [toss_winner],
        'venue': [venue]
    })
    
    # Encode the input data
    for column in input_data.columns:
        try:
            input_data[column] = encoders[column].transform(input_data[column])
        except ValueError as e:
            print(f"⚠️ Warning: Unknown value in {column}")
            print(f"Available values: {list(encoders[column].classes_)}")
            raise e
    
    # Make prediction
    prediction_encoded = model.predict(input_data)[0]
    predicted_winner = target_encoder.inverse_transform([prediction_encoded])[0]
    
    # Get prediction probabilities
    probabilities = model.predict_proba(input_data)[0]
    confidence = max(probabilities) * 100
    
    # Get probability for each team
    team_probs = {}
    for i, team in enumerate(target_encoder.classes_):
        team_probs[team] = probabilities[i] * 100
    
    return predicted_winner, confidence, team_probs

def print_prediction_analysis(team1, team2, toss_winner, venue, predicted_winner, confidence, team_probs):
    """
    Print detailed prediction analysis with visual formatting
    """
    print("\n" + "="*60)
    print("🏆 IPL MATCH WINNER PREDICTION")
    print("="*60)
    
    # Match details
    print("\n📋 MATCH DETAILS:")
    print(f"   🏏 Team 1: {team1}")
    print(f"   🏏 Team 2: {team2}")
    print(f"   🎲 Toss Winner: {toss_winner}")
    print(f"   📍 Venue: {venue}")
    
    # Prediction result
    print("\n🎯 PREDICTION RESULT:")
    print(f"   🏆 Winner: {predicted_winner.upper()}!")
    print(f"   📊 Confidence: {confidence:.2f}%")
    
    # Probability distribution
    print("\n📊 WIN PROBABILITY DISTRIBUTION:")
    print("-" * 40)
    
    # Sort teams by probability
    sorted_probs = sorted(team_probs.items(), key=lambda x: x[1], reverse=True)
    
    for team, prob in sorted_probs[:5]:  # Show top 5 most likely winners
        bar_length = int(prob / 2)
        bar = "█" * bar_length
        print(f"   {team[:25]:25} | {bar:50} {prob:5.1f}%")
    
    # Analysis
    print("\n💡 PREDICTION ANALYSIS:")
    print("-" * 40)
    
    # Home advantage check
    home_advantage = None
    if 'Mumbai' in venue and team1 == 'Mumbai Indians':
        home_advantage = team1
    elif 'Mumbai' in venue and team2 == 'Mumbai Indians':
        home_advantage = team2
    elif 'Chennai' in venue and team1 == 'Chennai Super Kings':
        home_advantage = team1
    elif 'Chennai' in venue and team2 == 'Chennai Super Kings':
        home_advantage = team2
    elif 'Bangalore' in venue and team1 == 'Royal Challengers Bangalore':
        home_advantage = team1
    elif 'Bangalore' in venue and team2 == 'Royal Challengers Bangalore':
        home_advantage = team2
    
    if home_advantage:
        print(f"   🏠 Home Advantage: {home_advantage} playing at home ground")
    
    # Toss advantage
    if toss_winner == predicted_winner:
        print(f"   🎲 Toss Advantage: {toss_winner} won toss and predicted to win")
    else:
        print(f"   🎲 Toss didn't favor the predicted winner")
    
    # Confidence level interpretation
    if confidence > 75:
        print(f"   🟢 High Confidence: Strong indicators favor {predicted_winner}")
    elif confidence > 60:
        print(f"   🟡 Medium Confidence: Close match expected")
    else:
        print(f"   🔴 Low Confidence: Very close contest predicted")

def run_interactive_test():
    """
    Interactive test mode with detailed analysis
    """
    # Load model and encoders
    model, encoders, target_encoder = load_model_and_encoders()
    
    # Get available options
    available_teams = list(encoders['team1'].classes_)
    available_venues = list(encoders['venue'].classes_)
    
    print("\n" + "="*60)
    print("🎮 INTERACTIVE PREDICTION MODE")
    print("="*60)
    
    print(f"\n📋 Available Teams:")
    for i, team in enumerate(available_teams, 1):
        print(f"   {i:2}. {team}")
    
    print(f"\n📋 Available Venues:")
    for i, venue in enumerate(available_venues, 1):
        print(f"   {i:2}. {venue}")
    
    print("\n" + "-"*40)
    
    # Get user input
    while True:
        try:
            team1 = input("\n🏏 Enter Team 1: ").strip()
            if team1 not in available_teams:
                print(f"❌ Invalid team. Choose from: {', '.join(available_teams)}")
                continue
            
            team2 = input("🏏 Enter Team 2: ").strip()
            if team2 not in available_teams:
                print(f"❌ Invalid team. Choose from: {', '.join(available_teams)}")
                continue
            
            if team1 == team2:
                print("❌ Teams must be different!")
                continue
            
            toss_winner = input("🎲 Enter Toss Winner: ").strip()
            if toss_winner not in [team1, team2]:
                print(f"❌ Toss winner must be either {team1} or {team2}")
                continue
            
            venue = input("📍 Enter Venue: ").strip()
            if venue not in available_venues:
                print(f"❌ Invalid venue. Choose from: {', '.join(available_venues)}")
                continue
            
            break
            
        except KeyboardInterrupt:
            print("\n\n👋 Exiting...")
            return
    
    # Make prediction
    predicted_winner, confidence, team_probs = predict_match(
        model, encoders, target_encoder,
        team1, team2, toss_winner, venue
    )
    
    # Print analysis
    print_prediction_analysis(team1, team2, toss_winner, venue, 
                            predicted_winner, confidence, team_probs)

if __name__ == "__main__":
    print("🏏 IPL Match Winner Prediction - Advanced Testing")
    print("="*60)
    
    # Run interactive test
    run_interactive_test()
    
    print("\n" + "="*60)
    print("👋 Thanks for using IPL Predictor!")
    print("="*60)