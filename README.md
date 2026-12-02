# Fake User Detection in Cloud Environments

A machine-learning-based application that analyzes cloud user activity
logs and identifies potentially fake or suspicious accounts using a
**Random Forest Classifier**. The project provides an interactive
Streamlit dashboard for uploading activity data, exploring user
behavior, reviewing predictions, and downloading detection results.

```{=html}
<p align="center">
```
`<b>`{=html}Cloud Activity Analysis · Behavioral Features · Random
Forest · Streamlit`</b>`{=html}
```{=html}
</p>
```
## Live Demo

Try the deployed application:\
[Fake User Detection -- Streamlit
App](https://fake-user-detction-mrdquqm9syvsyqww9tjgxs.streamlit.app/)

## Project Overview

Cloud platforms generate large volumes of authentication and access
events. Accounts with unusual login behavior, low multi-factor
authentication (MFA) usage, or activity from many IP addresses and
regions may require additional investigation.

This project uses behavioral patterns extracted from cloud activity logs
to classify users as:

-   **Real** -- activity is classified as consistent with normal user
    behavior.
-   **Fake** -- activity is classified as potentially suspicious based
    on the trained model.

The application displays a fake-user probability for each account. The
probability threshold can be adjusted in the dashboard to change how
predictions are classified.

> **Note:** This is a machine-learning project and decision-support
> prototype. A prediction is not proof that an account is fraudulent.
> Validate alerts using additional security evidence before taking
> action.

## Key Features

-   Upload cloud user activity logs in CSV format.
-   Validate the uploaded file for required columns.
-   Preview and explore the uploaded dataset.
-   Aggregate events by user and engineer behavioral features.
-   Predict Real or Fake users using a pre-trained Random Forest model.
-   Adjust the fake-user probability threshold.
-   View fake-user and real-user counts.
-   Visualize login-result distribution and prediction distribution.
-   Inspect model feature importance.
-   Filter results by user and minimum fake probability.
-   Download prediction results as a CSV file.
-   Download an example CSV template to prepare input data.

## Technology Stack

  Technology     Purpose
  -------------- --------------------------------------------
  Python         Core programming language
  Streamlit      Interactive web application
  Pandas         Data processing and feature engineering
  NumPy          Numerical operations
  Scikit-learn   Random Forest model and feature scaling
  Joblib         Saving and loading trained model artifacts
  Plotly         Interactive charts
  Matplotlib     Feature-importance visualization

## How It Works

1.  **Data input:** Upload a CSV containing cloud user activity records.
2.  **Validation:** The application checks whether the required columns
    are present.
3.  **Feature engineering:** Events are grouped by user to calculate
    behavioral indicators.
4.  **Scaling:** The saved `StandardScaler` transforms the features into
    the format expected by the trained model.
5.  **Prediction:** The Random Forest model calculates the probability
    that each user belongs to the fake-user class.
6.  **Classification:** The selected probability threshold determines
    the displayed Real/Fake label.
7.  **Visualization and export:** Review charts, inspect individual
    predictions, and download the results.

### Behavioral Features

The application derives the following features for each user:

  -----------------------------------------------------------------------
  Feature                             Description
  ----------------------------------- -----------------------------------
  `total_events`                      Total number of recorded events

  `failed_logins`                     Number of failed login attempts

  `success_logins`                    Number of successful login attempts

  `mfa_used_rate`                     Proportion of events where MFA was
                                      used

  `unique_ips`                        Number of distinct source IP
                                      addresses

  `unique_agents`                     Number of distinct user agents

  `unique_regions`                    Number of distinct regions

  `active_days`                       Number of days between the first
                                      and last recorded event, inclusive

  `events_per_day`                    Average recorded events per active
                                      day

  `failure_rate`                      Proportion of failed logins

  `success_rate`                      Proportion of successful logins

  `ip_diversity`                      Ratio of unique IP addresses to
                                      total events
  -----------------------------------------------------------------------

## Repository Structure

``` text
Fake-user-detction/
│
├── app.py                         # Streamlit dashboard and prediction workflow
├── algo.py                        # Dataset generation, feature engineering and model training
├── requirements.txt               # Python dependencies
│
├── cloudtrail_fake_user_dataset.csv # Cloud activity dataset
├── KDDTrain+.txt                  # Network intrusion dataset
│
├── fake_user_rf_model.pkl         # Trained Random Forest model
├── fake_user_scaler.pkl           # Fitted StandardScaler
├── feature_names.pkl              # Saved model feature names
│
└── README.md
```

## Getting Started

### 1. Clone the repository

``` bash
git clone https://github.com/biplabmahato/Fake-user-detction.git
cd Fake-user-detction
```

### 2. Create a virtual environment

**Windows**

``` bash
python -m venv venv
venv\Scripts\activate
```

If `python` is not recognized on Windows, try:

``` bash
py -m venv venv
venv\Scripts\activate
```

\*\* macOS / Linux \*\*

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Run the application

``` bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal, usually:

``` text
http://localhost:8501
```

## Training the Model

The repository includes `algo.py`, which generates a synthetic cloud
user activity dataset, performs feature engineering, trains a Random
Forest classifier, evaluates it, and saves the model artifacts.

To train the model again, run:

``` bash
python algo.py
```

The script generates or updates these files:

-   `fake_user_rf_model.pkl`
-   `fake_user_scaler.pkl`
-   `feature_names.pkl`

The Streamlit application loads the model and scaler from these files.
Keep the training and inference feature-engineering logic consistent.

## Input CSV Format

Upload a CSV file with the following required columns:

  Column           Example
  ---------------- ------------------------
  `user`           `user_0001`
  `timestamp`      `2025-10-01 08:45:00`
  `login_result`   `Success` or `Failure`
  `mfa_used`       `Yes` or `No`
  `source_ip`      `192.168.1.10`
  `user_agent`     `Chrome`
  `region`         `us-east-1`

A sample CSV template can also be downloaded directly from the Streamlit
application.

**Important:** The uploaded CSV must contain all seven required columns.
Use consistent timestamp formats and the expected `Success`/`Failure`
and `Yes`/`No` values for reliable processing.

## Understanding the Results

-   **Fake Users Detected:** Number of users classified as Fake.
-   **Real Users:** Number of users classified as Real.
-   **Fake Probability:** Model-estimated probability for the fake-user
    class.
-   **Threshold:** Probability cutoff used to convert the model score
    into a Real/Fake label.

For example, with a threshold of `0.50`, a user with a fake probability
of `0.78` is classified as Fake. Increasing the threshold generally
makes the classifier more conservative about assigning the Fake label;
decreasing it generally flags more users.

## Deployment

The application is deployed using Streamlit Community Cloud:

[Open Live
Application](https://fake-user-detction-mrdquqm9syvsyqww9tjgxs.streamlit.app/)

To deploy your own copy:

1.  Push the project to a GitHub repository.
2.  Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3.  Create a new app and select the repository.
4.  Set the main file path to `app.py`.
5.  Deploy the application.

Ensure the required model and scaler files are available in the deployed
repository or are generated as part of your deployment workflow.

## Current Scope and Limitations

-   The application currently accepts CSV input.
-   Predictions depend on the quality and completeness of the uploaded
    activity data.
-   The model is trained using synthetic cloud activity data generated
    by `algo.py`; results on real-world cloud logs may differ.
-   The probability threshold is configurable and should be selected
    based on validation data and the cost of false positives and false
    negatives.
-   The repository also contains a KDD dataset file, but the current
    fake-user dashboard workflow uses the cloud user activity features
    described above.

## Future Improvements

-   Add direct integration with AWS CloudTrail, Azure Monitor, and
    Google Cloud audit logs.
-   Support automatic normalization of logs from multiple cloud
    providers.
-   Add rule-based detection alongside machine-learning predictions.
-   Add explainable alerts with the behavioral indicators behind each
    prediction.
-   Introduce model evaluation reports, including precision, recall,
    F1-score, and a confusion matrix.
-   Add secure user authentication and role-based dashboard access.
-   Support continuous monitoring and alert notifications.

## Contributing

Contributions, suggestions, and bug reports are welcome.

1.  Fork the repository.
2.  Create a feature branch.
3.  Commit your changes.
4.  Push the branch and open a pull request.

## Author

**Biplab Mahato**

-   GitHub: [@biplabmahato](https://github.com/biplabmahato)
-   Project:
    [Fake-user-detction](https://github.com/biplabmahato/Fake-user-detction)

------------------------------------------------------------------------

If you find this project useful, consider giving the repository a ⭐.
