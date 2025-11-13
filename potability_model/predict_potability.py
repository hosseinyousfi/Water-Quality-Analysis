from pycaret import classification
import pandas as pd

potability_data_path = 'data.csv'
potability_model_path = 'Potability_model'
def predict_potability(data_path, model_path):
    # Load the dataset
    data = pd.read_csv(data_path)
    data = data.dropna()

    # Load the trained model
    model = classification.load_model(model_path)

    # Predict on new data
    predictions = classification.predict_model(model, data=data)
    return predictions

if __name__ == "__main__":
    predictions = predict_potability(potability_data_path, potability_model_path)
    print(predictions)