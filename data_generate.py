"""
Enhanced IPL Match Dataset Generator
Creates realistic IPL match data with team strengths, venue advantages, and historical patterns
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define IPL teams with their strengths (1-10 scale)
IPL_TEAMS = {
    'Mumbai Indians': 9.2,
    'Chennai Super Kings': 9.0,
    'Royal Challengers Bangalore': 8.0,
    'Kolkata Knight Riders': 7.8,
    'Delhi Capitals': 7.5,
    'Sunrisers Hyderabad': 7.3,
    'Rajasthan Royals': 7.0,
    'Punjab Kings': 6.8,
    'Gujarat Titans': 8.5,
    'Lucknow Super Giants': 7.2
}

# Define venues with home teams
VENUES = {
    'Wankhede Stadium, Mumbai': 'Mumbai Indians',
    'M. A. Chidambaram Stadium, Chennai': 'Chennai Super Kings',
    'M. Chinnaswamy Stadium, Bangalore': 'Royal Challengers Bangalore',
    'Eden Gardens, Kolkata': 'Kolkata Knight Riders',
    'Arun Jaitley Stadium, Delhi': 'Delhi Capitals',
    'Rajiv Gandhi International Stadium, Hyderabad': 'Sunrisers Hyderabad',
    'Sawai Mansingh Stadium, Jaipur': 'Rajasthan Royals',
    'Punjab Cricket Association Stadium, Mohali': 'Punjab Kings',
    'Narendra Modi Stadium, Ahmedabad': 'Gujarat Titans',
    'BRSABV Ekana Cricket Stadium, Lucknow': 'Lucknow Super Giants'
}

def calculate_win_probability(team1, team2, toss_winner, venue):
    """
    Calculate win probability based on multiple factors:
    - Team strength
    - Home advantage
    - Toss advantage
    - Historical performance
    """
    # Base probabilities from team strengths
    team1_strength = IPL_TEAMS[team1]
    team2_strength = IPL_TEAMS[team2]
    
    # Calculate base probability (normalized)
    total_strength = team1_strength + team2_strength
    prob_team1 = team1_strength / total_strength
    
    # Home advantage (20% boost)
    home_team = VENUES.get(venue)
    if home_team == team1:
        prob_team1 += 0.10
    elif home_team == team2:
        prob_team1 -= 0.10
    
    # Toss advantage (8% boost)
    if toss_winner == team1:
        prob_team1 += 0.08
    elif toss_winner == team2:
        prob_team1 -= 0.08
    
    # Add some randomness (realism)
    random_factor = np.random.normal(0, 0.05)
    prob_team1 += random_factor
    
    # Ensure probability stays within bounds
    prob_team1 = max(0.05, min(0.95, prob_team1))
    
    return prob_team1

def generate_match_result(team1, team2, toss_winner, venue):
    """Generate match winner based on calculated probability"""
    prob_team1 = calculate_win_probability(team1, team2, toss_winner, venue)
    
    # Determine winner
    if np.random.random() < prob_team1:
        return team1, prob_team1
    else:
        return team2, 1 - prob_team1

def generate_ipl_dataset(num_matches=2000):
    """
    Generate synthetic IPL match dataset with realistic patterns
    """
    matches = []
    teams_list = list(IPL_TEAMS.keys())
    
    for match_id in range(num_matches):
        # Randomly select two different teams
        team1, team2 = random.sample(teams_list, 2)
        
        # Randomly select venue
        venue = random.choice(list(VENUES.keys()))
        
        # Randomly select toss winner (can be either team)
        toss_winner = random.choice([team1, team2])
        
        # Generate match winner with probability
        winner, win_probability = generate_match_result(team1, team2, toss_winner, venue)
        
        # Create match record with additional metadata
        match = {
            'match_id': match_id + 1,
            'season': random.choice([2020, 2021, 2022, 2023]),
            'team1': team1,
            'team2': team2,
            'toss_winner': toss_winner,
            'venue': venue,
            'winner': winner,
            'win_probability': win_probability,
            'margin': random.randint(1, 100) if random.random() > 0.3 else None
        }
        
        matches.append(match)
    
    # Convert to DataFrame
    df = pd.DataFrame(matches)
    
    return df

def generate_team_statistics(df):
    """Generate team performance statistics"""
    stats = {}
    for team in IPL_TEAMS.keys():
        team_matches = df[(df['team1'] == team) | (df['team2'] == team)]
        team_wins = df[df['winner'] == team].shape[0]
        win_rate = (team_wins / team_matches.shape[0]) * 100 if team_matches.shape[0] > 0 else 0
        
        stats[team] = {
            'matches': team_matches.shape[0],
            'wins': team_wins,
            'win_rate': round(win_rate, 2)
        }
    
    return stats

def save_dataset():
    """
    Generate and save IPL dataset with statistics
    """
    print("🏏 Generating enhanced IPL match dataset...")
    print("="*50)
    
    # Generate dataset
    df = generate_ipl_dataset(2000)
    
    # Save to CSV
    df.to_csv('ipl_matches.csv', index=False)
    
    # Generate team statistics
    team_stats = generate_team_statistics(df)
    
    print(f"✅ Dataset generated successfully!")
    print(f"📊 Total matches: {len(df)}")
    print(f"📋 Columns: {list(df.columns)}")
    print(f"\n🏆 Team Performance Statistics:")
    print("-" * 40)
    
    for team, stats in sorted(team_stats.items(), key=lambda x: x[1]['win_rate'], reverse=True):
        print(f"{team:35} | Matches: {stats['matches']:3} | Wins: {stats['wins']:3} | Win Rate: {stats['win_rate']:5.1f}%")
    
    print(f"\n💾 Dataset saved as 'ipl_matches.csv'")
    print(f"\n📈 Sample data:")
    print(df.head(10))
    
    return df

if __name__ == "__main__":
    save_dataset()