import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import math

class HilalPredictor:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def generate_training_data(self, n_samples=500):
        np.random.seed(42)
        
        altitude = np.random.uniform(0, 15, n_samples)
        elongation = np.random.uniform(0, 20, n_samples)
        age = np.random.uniform(0, 48, n_samples)
        weather = np.random.uniform(0, 100, n_samples)
        
        visible = []
        for i in range(n_samples):
            meets_criteria = (altitude[i] >= 3) and (elongation[i] >= 6.4)
            
            if altitude[i] < 2.5:
                prob_visible = 0.0
            elif altitude[i] < 3:
                prob_visible = 0.1
            elif altitude[i] < 4:
                prob_visible = 0.6
            else:
                prob_visible = 0.95
            
            if meets_criteria and np.random.random() < prob_visible and weather[i] > 30:
                visible.append(1)
            else:
                visible.append(0)
        
        df = pd.DataFrame({
            'altitude': altitude,
            'elongation': elongation,
            'age': age,
            'weather': weather,
            'visible': visible
        })
        
        return df
    
    def train(self, df):
        X = df[['altitude', 'elongation', 'age', 'weather']]
        y = df['visible']
        
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        self.feature_importance = dict(zip(
            ['altitude', 'elongation', 'age', 'weather'],
            self.model.feature_importances_
        ))
        
    def predict_probability(self, altitude, elongation, age, weather=80):
        if not self.is_trained:
            raise Exception("Model must be trained first!")
        
        X = np.array([[altitude, elongation, age, weather]])
        X_scaled = self.scaler.transform(X)
        
        prob = self.model.predict_proba(X_scaled)[0][1]
        
        return prob


def parse_coordinate(deg_str, min_str, sec_str):
    deg = float(deg_str)
    min_val = float(min_str)
    sec = float(sec_str)
    
    decimal = abs(deg) + min_val/60 + sec/3600
    
    if deg < 0:
        decimal = -decimal
    
    return decimal


def calculate_elongation(sun_az, sun_alt, moon_az, moon_alt):
    sun_alt_rad = math.radians(sun_alt)
    moon_alt_rad = math.radians(moon_alt)
    delta_az_rad = math.radians(moon_az - sun_az)
    
    cos_elongation = (math.sin(sun_alt_rad) * math.sin(moon_alt_rad) + 
                      math.cos(sun_alt_rad) * math.cos(moon_alt_rad) * math.cos(delta_az_rad))
    
    cos_elongation = max(-1, min(1, cos_elongation))
    
    elongation = math.degrees(math.acos(cos_elongation))
    
    return elongation


def input_observation_data():
    print("\n" + "="*70)
    print("OBSERVATION DATA INPUT (from Stellarium)")
    print("="*70)
    
    print("\nObservation Date & Time:")
    date_str = input("  Date (format: DD-MM-YYYY): ")
    time_str = input("  Time (format: HH:MM): ")
    
    print("\nSun Data:")
    print("  Enter Azimuth and Altitude:")
    sun_az_deg = float(input("    Azimuth - Degrees (deg): "))
    sun_az_min = float(input("    Azimuth - Minutes ('): "))
    sun_az_sec = float(input("    Azimuth - Seconds (\"): "))
    sun_az = parse_coordinate(sun_az_deg, sun_az_min, sun_az_sec)
    
    sun_alt_deg = float(input("    Altitude - Degrees (deg): "))
    sun_alt_min = float(input("    Altitude - Minutes ('): "))
    sun_alt_sec = float(input("    Altitude - Seconds (\"): "))
    sun_alt = parse_coordinate(sun_alt_deg, sun_alt_min, sun_alt_sec)
    
    print("\nMoon Data:")
    print("  Enter Azimuth and Altitude:")
    moon_az_deg = float(input("    Azimuth - Degrees (deg): "))
    moon_az_min = float(input("    Azimuth - Minutes ('): "))
    moon_az_sec = float(input("    Azimuth - Seconds (\"): "))
    moon_az = parse_coordinate(moon_az_deg, moon_az_min, moon_az_sec)
    
    moon_alt_deg = float(input("    Altitude - Degrees (deg): "))
    moon_alt_min = float(input("    Altitude - Minutes ('): "))
    moon_alt_sec = float(input("    Altitude - Seconds (\"): "))
    moon_alt = parse_coordinate(moon_alt_deg, moon_alt_min, moon_alt_sec)
    
    print("\nTime of Conjunction (Ijtimak):")
    ijtimak_date = input("  Date (format: DD-MM-YYYY): ")
    ijtimak_time = input("  Time (format: HH:MM): ")
    
    obs_datetime = datetime.strptime(f"{date_str} {time_str}", "%d-%m-%Y %H:%M")
    ijtimak_datetime = datetime.strptime(f"{ijtimak_date} {ijtimak_time}", "%d-%m-%Y %H:%M")
    age_hours = (obs_datetime - ijtimak_datetime).total_seconds() / 3600
    
    elongation = calculate_elongation(sun_az, sun_alt, moon_az, moon_alt)
    
    print("\nWeather Condition:")
    weather = float(input("  Weather quality (0-100%, default 80): ") or 80)
    
    return {
        'date': date_str,
        'time': time_str,
        'sun_az': sun_az,
        'sun_alt': sun_alt,
        'moon_az': moon_az,
        'moon_alt': moon_alt,
        'altitude': moon_alt,
        'elongation': elongation,
        'age': age_hours,
        'weather': weather
    }


def display_results(data, probability):
    print("\n" + "="*70)
    print("CALCULATION RESULTS")
    print("="*70)
    
    print(f"\nObservation Date: {data['date']} {data['time']}")
    
    print(f"\nHilal Parameters:")
    print(f"   Hilal Altitude : {data['altitude']:.3f} deg")
    print(f"   Elongation     : {data['elongation']:.3f} deg")
    print(f"   Moon Age       : {data['age']:.2f} hours")
    print(f"   Weather Quality: {data['weather']:.0f}%")
    
    print(f"\nIRNU Criteria Evaluation:")
    alt_status = "MET" if data['altitude'] >= 3 else "NOT MET"
    elo_status = "MET" if data['elongation'] >= 6.4 else "NOT MET"
    print(f"   Altitude >= 3 deg  : {data['altitude']:.3f} deg {alt_status}")
    print(f"   Elongation >= 6.4 deg: {data['elongation']:.3f} deg {elo_status}")
    
    print(f"\nMachine Learning Prediction Result:")
    print(f"   Visibility Probability: {probability:.1%}")
    
    if probability >= 0.5:
        status = "VISIBLE"
        color = "\033[92m"
    else:
        status = "NOT VISIBLE"
        color = "\033[91m"
    
    print(f"   Status               : {color}{status}\033[0m")
    
    print("\n" + "="*70)


def main():
    print("="*70)
    print("HILAL PREDICTION - MACHINE LEARNING (INTERACTIVE)")
    print("   Input data from Stellarium for accurate prediction")
    print("="*70)
    
    print("\nTraining model with synthetic data...")
    predictor = HilalPredictor()
    df = predictor.generate_training_data(n_samples=500)
    predictor.train(df)
    print("Model is ready to use!")
    
    observations = []
    
    while True:
        data = input_observation_data()
        observations.append(data)
        
        probability = predictor.predict_probability(
            altitude=data['altitude'],
            elongation=data['elongation'],
            age=data['age'],
            weather=data['weather']
        )
        
        display_results(data, probability)
        
        print("\n" + "="*70)
        another = input("Add another observation? (y/n): ").lower()
        if another != 'y':
            break
    
    if len(observations) > 1:
        print("\n" + "="*70)
        print("COMPARISON OF ALL OBSERVATIONS")
        print("="*70)
        
        print(f"\n{'Date':<15} {'Altitude':<10} {'Elongation':<12} {'Age':<8} {'Probability':<12} {'Status'}")
        print("-"*80)
        
        for obs in observations:
            prob = predictor.predict_probability(
                altitude=obs['altitude'],
                elongation=obs['elongation'],
                age=obs['age'],
                weather=obs['weather']
            )
            
            status = "YES" if prob >= 0.5 else "NO"
            print(f"{obs['date']:<15} {obs['altitude']:<10.3f} deg {obs['elongation']:<10.3f} deg {obs['age']:<8.1f}h {prob:<12.1%} {status}")
        
        print("\n" + "="*70)
        print("CONCLUSION")
        print("="*70)
        
        visible_dates = [obs for obs in observations 
                        if predictor.predict_probability(obs['altitude'], obs['elongation'], 
                                                        obs['age'], obs['weather']) >= 0.5]
        
        if len(visible_dates) > 0:
            first_visible = visible_dates[0]
            print(f"\nHilal first visible on: {first_visible['date']}")
            print(f"   Probability: {predictor.predict_probability(first_visible['altitude'], first_visible['elongation'], first_visible['age'], first_visible['weather']):.1%}")
            print(f"\nPrediction for 1 Shawwal 1447 H:")
            visible_date = datetime.strptime(first_visible['date'], "%d-%m-%Y")
            eid_date = visible_date + timedelta(days=1)
            print(f"   {eid_date.strftime('%A, %d %B %Y')}")
        else:
            print("\nHilal is not visible on all observation dates")
            print("   Ramadan is completed to 30 days (istikmal)")
    
    print("\n" + "="*70)
    print("Thank you for using this hilal prediction!")
    print("="*70)


if __name__ == "__main__":
    main()