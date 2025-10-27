import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the trained model and scaler
model = joblib.load('churn_pred final/churn_model.pkl')
scaler = joblib.load('churn_pred final/scaler_model.pkl')

# Define the Streamlit app
st.title("Customer Churn Prediction")
st.write("This app predicts whether a customer is likely to churn based on their details.")

# Create tabs
tab1, tab2 = st.tabs(["Manual Input", "Upload File"])

with tab1:
    st.header("Manual Input")
    # Input fields for user data
    account_age = st.slider("Account Age (months)", 0, 120, 24)
    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
    total_charges = st.number_input("Total Charges", min_value=0.0, value=1000.0)
    viewing_hours = st.number_input("Viewing Hours Per Week", min_value=0.0, value=10.0)
    avg_viewing_duration = st.number_input("Average Viewing Duration (minutes)", min_value=0.0, value=30.0)
    content_downloads = st.number_input("Content Downloads Per Month", min_value=0, value=5)
    user_rating = st.slider("User Rating (1-5)", 1, 5, 3)
    support_tickets = st.number_input("Support Tickets Per Month", min_value=0, value=1)
    watchlist_size = st.number_input("Watchlist Size", min_value=0, value=10)

    # Categorical inputs
    subscription_type = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    content_type = st.selectbox("Content Type", ["Movies", "TV Shows", "Both"])
    multi_device_access = st.selectbox("Multi-Device Access", ["Yes", "No"])
    device_registered = st.selectbox("Device Registered", ["Computer", "Mobile", "TV", "Tablet"])
    genre_preference = st.selectbox("Genre Preference", ["Action", "Comedy", "Drama", "Fantasy", "Sci-Fi"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    parental_control = st.selectbox("Parental Control", ["Yes", "No"])
    subtitles_enabled = st.selectbox("Subtitles Enabled", ["Yes", "No"])

    # Process inputs
    input_data = pd.DataFrame({
        'AccountAge': [account_age],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'ViewingHoursPerWeek': [viewing_hours],
        'AverageViewingDuration': [avg_viewing_duration],
        'ContentDownloadsPerMonth': [content_downloads],
        'UserRating': [user_rating],
        'SupportTicketsPerMonth': [support_tickets],
        'WatchlistSize': [watchlist_size],
        'SubscriptionType': [subscription_type],
        'PaymentMethod': [payment_method],
        'PaperlessBilling': [paperless_billing],
        'ContentType': [content_type],
        'MultiDeviceAccess': [multi_device_access],
        'DeviceRegistered': [device_registered],
        'GenrePreference': [genre_preference],
        'Gender': [gender],
        'ParentalControl': [parental_control],
        'SubtitlesEnabled': [subtitles_enabled]
    })

    # Add interaction feature
    input_data['Charges_Hours_Interaction'] = input_data['MonthlyCharges'] * input_data['ViewingHoursPerWeek']

    # Apply preprocessing
    numerical_columns = ['AccountAge', 'MonthlyCharges', 'TotalCharges', 'ViewingHoursPerWeek',
                         'AverageViewingDuration', 'ContentDownloadsPerMonth', 'UserRating',
                         'SupportTicketsPerMonth', 'WatchlistSize']
    input_data[numerical_columns] = scaler.transform(input_data[numerical_columns])

    # Binning 'AccountAge' into categories (on scaled value to match notebook)
    input_data['AccountAge_bin'] = pd.cut(input_data['AccountAge'], 
                                          bins=[-np.inf, 12, 36, 60, np.inf], 
                                          labels=['New', '1-3 years', '3-5 years', '5+ years'])

    # One-hot encode categorical columns including bin
    categorical_columns = ['SubscriptionType', 'PaymentMethod', 'PaperlessBilling', 'ContentType',
                           'MultiDeviceAccess', 'DeviceRegistered', 'GenrePreference', 'Gender',
                           'ParentalControl', 'SubtitlesEnabled', 'AccountAge_bin']
    input_data = pd.get_dummies(input_data, columns=categorical_columns, drop_first=True)

    # Align input data with training data columns
    model_features = model.get_booster().feature_names
    input_data = input_data.reindex(columns=model_features, fill_value=0)

    # Make prediction
    if st.button(" Predict Churn "):
        prediction = model.predict(input_data)
        prediction_proba = model.predict_proba(input_data)[:, 1]
        if prediction[0] == 1:
            st.error(f"The customer is likely to churn. Probability: {prediction_proba[0]:.2f}")
        else:
            st.success(f"The customer is not likely to churn. Probability: {1 - prediction_proba[0]:.2f}")

with tab2:
    st.header("Upload File")
    uploaded_file = st.file_uploader("Upload a CSV file with customer data", type="csv")
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Uploaded data preview:")
        st.dataframe(df.head())

        # Option to select or enter Customer ID
        selection_method = st.radio("How would you like to select the customer?", ("Select from list", "Enter Customer ID"))

        if selection_method == "Select from list":
            customer_ids = df['CustomerID'].tolist()
            selected_customer_id = st.selectbox("Select Customer ID", customer_ids)
        else:
            entered_customer_id = st.text_input("Enter Customer ID")
            if entered_customer_id:
                if entered_customer_id in df['CustomerID'].values:
                    selected_customer_id = entered_customer_id
                else:
                    st.error(f"Customer ID '{entered_customer_id}' not found in the uploaded file.")
                    selected_customer_id = None
            else:
                selected_customer_id = None

        if selected_customer_id:
            customer_data = df[df['CustomerID'] == selected_customer_id].drop(columns=['CustomerID']).iloc[0]

            # Process the selected customer's data
            input_data = pd.DataFrame([customer_data])

            # Add interaction feature
            input_data['Charges_Hours_Interaction'] = input_data['MonthlyCharges'] * input_data['ViewingHoursPerWeek']

            # Apply preprocessing
            numerical_columns = ['AccountAge', 'MonthlyCharges', 'TotalCharges', 'ViewingHoursPerWeek',
                                 'AverageViewingDuration', 'ContentDownloadsPerMonth', 'UserRating',
                                 'SupportTicketsPerMonth', 'WatchlistSize']
            input_data[numerical_columns] = scaler.transform(input_data[numerical_columns])

            # Binning 'AccountAge' into categories (on scaled value to match notebook)
            input_data['AccountAge_bin'] = pd.cut(input_data['AccountAge'], 
                                                  bins=[-np.inf, 12, 36, 60, np.inf], 
                                                  labels=['New', '1-3 years', '3-5 years', '5+ years'])

            # One-hot encode categorical columns including bin
            categorical_columns = ['SubscriptionType', 'PaymentMethod', 'PaperlessBilling', 'ContentType',
                                   'MultiDeviceAccess', 'DeviceRegistered', 'GenrePreference', 'Gender',
                                   'ParentalControl', 'SubtitlesEnabled', 'AccountAge_bin']
            input_data = pd.get_dummies(input_data, columns=categorical_columns, drop_first=True)

            # Align input data with training data columns
            model_features = model.get_booster().feature_names
            input_data = input_data.reindex(columns=model_features, fill_value=0)

            # Make prediction
            if st.button("Predict Churn"):
                prediction = model.predict(input_data)
                prediction_proba = model.predict_proba(input_data)[:, 1]
                if prediction[0] == 1:
                    st.error(f"The customer is likely to churn. Probability: {prediction_proba[0]:.2f}")
                else:
                    st.success(f"The customer is not likely to churn. Probability: {1 - prediction_proba[0]:.2f}")
