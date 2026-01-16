# Heart Disease Prediction Web App 

A Flask-based web application that predicts the risk of heart disease
using a pre-trained machine learning model. Users can enter their health
parameters via an interactive web interface and receive real-time,
interpretable predictions.

------------------------------------------------------------------------

##  Features

-   **Multi-class Heart Disease Prediction** using a trained ML model
    (`best_heart_disease_model.pkl`)
-   **User-friendly Web Interface** built with HTML, CSS, and JavaScript
-   **Flask REST API Backend** with clear prediction endpoints
-   **Responsive Design** (works on mobile, tablet, and desktop)
-   **Structured Project Layout** suitable for deployment

------------------------------------------------------------------------

## Project Structure

    DEPLOYMENT/
    │
    ├── static/
    │   ├── js/
    │   │   └── script.js              # Frontend interactivity & API calls
    │   └── style.css                  # UI styling
    │
    ├── templates/
    │   └── 25RP21659_index.html       # Main web interface
    │
    ├── app_25RP21659.py               # Flask application
    ├── best_heart_disease_model.pkl   # Trained ML model
    ├── class_names.txt                # Model class labels
    ├── feature_columns.txt            # Expected feature order
    └── requirements.txt               # Python dependencies

------------------------------------------------------------------------

##  Installation & Setup

### 1. Clone the repository

``` bash
git clone <repository_url>
cd DEPLOYMENT
```

### 2. Create a virtual environment (recommended)

``` bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

##  Running the Application

Start the Flask server:

``` bash
python app_25RP21659.py
```

Then open your browser and visit:

    http://127.0.0.1:5000/

Fill in the form and submit to receive a prediction.

------------------------------------------------------------------------

##  File Descriptions

  File                               Purpose
  ---------------------------------- -----------------------------------------
  `app_25RP21659.py`                 Main Flask backend handling predictions
  `best_heart_disease_model.pkl`     Trained ML model
  `class_names.txt`                  Defines prediction categories
  `feature_columns.txt`              Defines input feature order
  `templates/25RP21659_index.html`   Frontend UI
  `static/js/script.js`              Handles form submission & API calls
  `static/style.css`                 Styles the UI

------------------------------------------------------------------------

##  Important Notes

-   Ensure input features match `feature_columns.txt`
-   This system is for educational purposes only
-   It should **not** replace professional medical advice

------------------------------------------------------------------------

## License

MIT License --- free to use for educational and research purposes.
