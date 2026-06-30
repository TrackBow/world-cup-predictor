# World Cup 2026 Predictor

A statistical prediction and simulation engine for the 2026 FIFA World Cup. This project leverages historical international football match data dating back to 1872 to evaluate team strengths using a dynamic Elo rating system, recent form tracking, and tournament outcomes simulated via a Monte Carlo approach.

## Features
- **Automated Data Pipeline**: Automatically fetches up-to-date historical international match datasets.
- **Elo & Form Modeling**: Dynamically calculates historical Elo ratings for every nation and extracts recent performance metrics (goals scored/conceded averages).
- **Logistic Regression Model**: Trains a standardized classification model to estimate match outcomes (Win, Draw, Loss).
- **Monte Carlo Simulations**: Simulates the full knockout stage (starting from the Round of 32) over 10,000 iterations to generate robust tournament probabilities.
- **Data Visualization**: Generates clear, structured horizontal bar charts using Matplotlib and Seaborn to visualize championship favorites.

## Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone [https://github.com/TrackBow/world-cup-predictor.git](https://github.com/TrackBow/world-cup-predictor.git)
   cd world-cup-predictor 
   ```

  2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv .venv
    # On Windows (PowerShell):
    .\.venv\Scripts\Activate.ps1
    ```

  3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage
  1.  **Run the Terminal-Based Monte Carlo Simulation**
  To run the 10,000 tournament simulations and print the detailed progression probability table directly in your terminal:
  ```bash
     python monte_carlo_simulation.py
    ```
2.  **Generate the Visual Analytics Chart**
  To run the simulation pipeline and generate a clean probability distribution chart of the tournament favorites:
  ```bash
     python plot_predictions.py
    ```

The resulting figure will be saved automatically under data/processed/chances_victoire.png.

## Project Structure
- main.py: Main execution pipeline handling data fetching and feature engineering.

- monte_carlo_simulation.py: Core algorithm managing tournament matrix simulation runs.

- plot_predictions.py: Visualization script mapping simulation outputs using Seaborn and Matplotlib.

- src/: Core logic packages (data loading, historical feature computing, model evaluation).

- requirements.txt: List of dependencies required to run the environment.

- .gitignore: Rules filtering out virtual environments and heavy local raw data matrices from version control.

