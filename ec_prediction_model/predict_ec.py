import pandas as pd
from pycaret.regression import load_model, predict_model
import warnings

# Suppress PyCaret warnings
warnings.filterwarnings("ignore")

MODEL_COLUMNS = [
    'Sal-B', 'Mah-B', 'debi', 'river_آب سبزه', 'river_آب سرده', 'river_آب كوهرنگ', 
    'river_آب ونك', 'river_آبسرد', 'river_آبگرمه', 'river_آقبلاق', 'river_اروند', 
    'river_اروند رود', 'river_اروندرود', 'river_ازنا', 'river_بازفت', 'river_بالارود', 
    'river_بختياري', 'river_بزرگ', 'river_بهشت آباد', 'river_بياتون', 'river_بيرگان', 
    'river_تلوك', 'river_تيره', 'river_تيره\u200c', 'river_جونقان', 'river_خانميرزا', 
    'river_دره تخت', 'river_دز', 'river_زاز', 'river_سراب بابا حيدر', 'river_سراب سفيد', 
    'river_سرخاب', 'river_سرخون', 'river_سزار', 'river_سندگان', 'river_سوسرا', 
    'river_سولگان', 'river_سيلاخور', 'river_شاوور', 'river_شطيط', 'river_شور', 
    'river_شور - كارون', 'river_قلعه نو', 'river_قليان', 'river_كارون', 'river_كارون\u200c', 
    'river_كاكلستان', 'river_كرخه', 'river_كمندان', 'river_كهنك', 'river_كيار', 
    'river_ماربره', 'river_مرغاب - كارون', 'river_منج', 'river_نهر شاوور', 'river_نهر عتيج', 
    'river_چشمه', 'river_چشمه برم', 'river_چشمه پير غار', 'river_چغاخور', 'river_گرد بيشه', 
    'river_گرگر', 'river_گرگك', 'river_گله رود', 'station_آبفا خرمشهر', 'station_ارمند', 
    'station_اروند رود خرمشهر', 'station_انديكا- تنگ دولاب', 'station_اهواز', 
    'station_بامدژ', 'station_بروجرد سازمان آب', 'station_بزازنا', 'station_بندقير', 
    'station_بهشت آباد', 'station_بي بي ترخون', 'station_بياتون', 'station_بيدله', 
    'station_تله زنگ', 'station_تنگ دركش وركش', 'station_تنگ دهنو', 
    'station_تنگ محمد حاجي(بزازنا', 'station_تنگ پردنجان', 'station_تنگ پنج -سزار', 
    'station_تنگ پنج بختياري', 'station_تيمورخان', 'station_تپه چغا', 'station_تگرگ آب', 
    'station_جلوگير -مرغاب', 'station_حرمله', 'station_خراجي', 'station_خسروآباد-اروند', 
    'station_دارخوين', 'station_دره تخت-دره تخت', 'station_دره تخت-ماربره', 
    'station_دزفول', 'station_دزك آباد', 'station_دشت بزرگ', 'station_ده قرح', 
    'station_ده چشمه', 'station_دو آب-تيره', 'station_دورود-تيره', 'station_دورود-ماربره', 
    'station_دوكوهه', 'station_ديريفارم', 'station_رحيم آباد-سيلاخور', 'station_رفن', 
    'station_زرين درخت', 'station_زورآباد-دهنوباقر', 'station_سكانه-قليان', 
    'station_سوسرا', 'station_سوسن', 'station_سولگان', 'station_سپيددشت-زاز', 
    'station_سپيددشت-سزار', 'station_شوشتر-گرگر', 'station_عرب اسد', 'station_فارسيات', 
    'station_كاج', 'station_كاظم آباد-بختياري', 'station_كاكلستان', 'station_كانال قدس', 
    'station_كشور', 'station_كمال صالح', 'station_كمندان', 'station_كوه سوخته', 
    'station_لردگان', 'station_لندي', 'station_مروئك\u200c', 'station_مروك-دوخواهران', 
    'station_ملاثاني', 'station_مورز', 'station_ولي اباد', 'station_ونايي-سراب سفيد', 
    'station_ونايي-گله رود', 'station_يزد نو', 'station_پل  اميد آباد', 
    'station_پل شالو-سد كارون3', 'station_پل شاوور', 'station_پل فرمانداري', 
    'station_پل كره بس', 'station_پل ماري', 'station_چشمه برم جمال', 
    'station_چغازنبيل- شهرك صنعتي', 'station_چم زمان-ازنا', 'station_چم چيت', 
    'station_گتوند', 'station_گدارلندر', 'station_گرد بيشه'
]

# Load the entire saved model pipeline
try:
    pipeline = load_model('ec_prediction_model')
    print("EC Prediction Pipeline loaded successfully.")
except Exception as e:
    print(f"Error loading model pipeline 'ec_prediction_model.pkl'.")
    print("Please ensure the file is in the same directory.")
    print(f"Error: {e}")
    pipeline = None

def predict_ec_func(input_data_dict):
    """
    Predicts Electric Conductivity (Ec) from a dictionary of raw input data.
    
    Args:
        input_data_dict (dict): A dictionary containing the raw feature values. 
        Must include 'Sal-B', 'Mah-B', 'debi', 'river', and 'station'.
    
    Returns:
        float: The predicted Ec value, or None if prediction fails.
    """
    if pipeline is None:
        print("Prediction pipeline is not loaded. Cannot make prediction.")
        return None

    try:
        # Create a template DataFrame with all columns, initialized to 0
        input_df = pd.DataFrame(columns=MODEL_COLUMNS, index=[0]).fillna(0)

        # Fill in the non-one-hot-encoded values
        input_df.at[0, 'Sal-B'] = input_data_dict['Sal-B']
        input_df.at[0, 'Mah-B'] = input_data_dict['Mah-B']
        input_df.at[0, 'debi'] = input_data_dict['debi']
        
        # Create the one-hot encoded column names
        river_col = f"river_{input_data_dict['river']}"
        station_col = f"station_{input_data_dict['station']}"
        
        # Set the correct one-hot-encoded columns to 1
        # We check if the column exists first, in case of new/unseen data
        if river_col in input_df.columns:
            input_df.at[0, river_col] = 1
        else:
            print(f"Warning: Unknown river '{input_data_dict['river']}'. Prediction may be inaccurate.")
            
        if station_col in input_df.columns:
            input_df.at[0, station_col] = 1
        else:
            print(f"Warning: Unknown station '{input_data_dict['station']}'. Prediction may be inaccurate.")

        # Use predict_model on the correctly-formatted DataFrame
        predictions = predict_model(pipeline, data=input_df)
        
        # Extract the final prediction from the 'prediction_label' column
        final_prediction = predictions['prediction_label'].iloc[0]
        
        return final_prediction
    
    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return None

if __name__ == "__main__":
    # Create a dictionary with some example data.
    sample_data = {
        'Sal-B': 104,
        'Mah-B': 10,  
        'debi': 150.7,    
        'river': 'کارون',
        'station': 'اهواز'
    }
    
    # Get the prediction
    predicted_value = predict_ec(sample_data)
    
    if predicted_value is not None:
        print(f"\n--- Example Prediction ---")
        print(f"Input data: {sample_data}")
        print(f"Predicted Ec: {predicted_value:.2f}")

    sample_data_2 = {
        'Sal-B': 102,
        'Mah-B': 2,   
        'debi': 320.0,
        'river': 'كارون',
        'station': 'اهواز'
    }
    
    predicted_value_2 = predict_ec(sample_data_2)
    
    if predicted_value_2 is not None:
        print(f"\n--- Example Prediction 2 ---")
        print(f"Input data: {sample_data_2}")
        print(f"Predicted Ec: {predicted_value_2:.2f}")