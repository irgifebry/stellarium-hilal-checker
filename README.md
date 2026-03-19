# Stellarium Hilal Checker

A Python-based interactive command-line application that predicts the visibility of the Hilal (new crescent moon) using a Machine Learning approach (Random Forest Classifier) combined with astronomical data from Stellarium.

## Features

- **Interactive Observer Input**: Easily input Sun and Moon coordinate data (Azimuth and Altitude) obtained from Stellarium or similar astronomical software.
- **Machine Learning Prediction**: Utilizes a Random Forest model trained on generated synthetic data reflecting visibility probability based on Altitude, Elongation, Moon Age, and Weather Conditions.
- **Topocentric Elongation Calculation**: Accurately computes the angular distance between the Sun and the Moon using spherical trigonometry.
- **IRNU Criteria Evaluation**: Compares the entered observational data against standard IRNU criteria (Altitude >= 3 degrees, Elongation >= 6.4 degrees).
- **Multi-Observation Analysis**: Allows comparing multiple consecutive dates to determine the exact first day the Hilal becomes visible and concluding the start of the next Islamic month.

## Requirements

- Python 3.7+
- NumPy
- Pandas
- Scikit-Learn
- Matplotlib

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/irgifebry/stellarium-hilal-checker.git
   cd stellarium-hilal-checker
   ```

2. Create and activate a Virtual Environment (Recommended):

   **For Linux/macOS:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   **For Windows (Command Prompt):**
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```

   **For Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Where to Get the Data
To use this application, you need accurate astronomical data. It is highly recommended to use **Stellarium**, a free open-source planetarium software.

1. Open Stellarium and configure your exact location.
2. Set the date and time to sunset (maghrib) on the day of observation (typically the 29th of the lunar month).
3. Click on the **Sun**, and record its Azimuth and Altitude (in Degrees, Minutes, and Seconds).
4. Click on the **Moon**, and record its Azimuth and Altitude (in Degrees, Minutes, and Seconds).
5. The Time of Conjunction (Ijtimak) can be approximated by reversing the time until the Moon and Sun are at their closest angular distance, or by using Stellarium's Ephemeris tool.

### Running the Application
Make sure your virtual environment is activated, then run the main Python script from your terminal:

**For Linux/macOS:**
```bash
python3 stellarium-hilal-checker.py
```

**For Windows:**
```cmd
python stellarium-hilal-checker.py
```

Follow the on-screen interactive prompts. You will be asked to enter:
1. The Date and Time of observation.
2. The Sun's Azimuth and Altitude in Degrees, Minutes, and Seconds (DMS).
3. The Moon's Azimuth and Altitude in DMS.
4. The Date and Time of Conjunction (Ijtimak).
5. Current local weather condition (in percentage, default is 80%).

The application will display the calculated parameters, evaluate them against formal criteria, and output a Machine Learning prediction on whether the Hilal will be visible.

## License

This project is open-source and free to be used for astronomical and educational purposes.
