import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle


def get_clean_data():
    data = pd.read_csv("../data/data.csv")

    data = data.drop(columns=["Unnamed: 32", "id"], axis=1)

    data["diagnosis"] = data["diagnosis"].map({"M": 1, "B": 0})

    return data

def creat_model(data):
    X = data.drop(columns=["diagnosis"], axis=1)
    y = data["diagnosis"]

    #split the data into training and testing sets
    # First split: Train (60%) and Temp (40%)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)

    # Second split: Validation (20%) and Test (20%)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # Here you can create and train your model using X_scaled and y_train
    model = LogisticRegression()
    model.fit(X_scaled, y_train)

    # You can also evaluate your model on the validation set (X_val, y_val) and test set (X_test, y_test) if needed
    #X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    #y_pred_val = model.predict(X_val_scaled)
    y_pred_test = model.predict(X_test_scaled)

    #print("Model Accuracy on Validation Set:", accuracy_score(y_val, y_pred_val))
    print("Model Accuracy on Test Set:", accuracy_score(y_test, y_pred_test))

    #print("Classification Report on Validation Set:\n", classification_report(y_val, y_pred_val))
    print("Classification Report on Test Set:\n", classification_report(y_test, y_pred_test))

    cm = confusion_matrix(y_test, y_pred_test)
    print("Confusion Matrix on Test Set:\n", cm)

    return model, scaler


def main():
    data = get_clean_data()

    model, scaler = creat_model(data)
    # Save the model and scaler to disk
    with open("../model/logistic_model.pkl", "wb") as model_file:
        pickle.dump(model, model_file)
    
    with open("../model/scaler.pkl", "wb") as scaler_file:
        pickle.dump(scaler, scaler_file)

if __name__ == "__main__":
    main()