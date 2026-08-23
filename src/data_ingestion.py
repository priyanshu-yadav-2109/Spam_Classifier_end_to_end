import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging
import yaml



# Ensure the 'logs' directory exists
log_dir='logs'
os.makedirs(log_dir,exist_ok=True)

#logging configuration
logger=logging.getLogger('data_ingestion')
logger.setLevel(logging.DEBUG)

console_handler=logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

log_file_path=os.path.join(log_dir,'data_ingestion.log')
file_handler=logging.FileHandler(log_file_path)
file_handler.setLevel(logging.DEBUG)

formatter=logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)


logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters retrieved from %s', params_path)
        return params
    except FileNotFoundError:
        logger.error('File not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s', e)
        raise
    
def load_data(data_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df=pd.read_csv(data_path)
        logger.debug(f"Data Loaded successfully from {data_path}")
        return df
    except pd.errors.ParserError as e:
        logger.error(f"Parser error occurred while loading data from {data_path}: {e}")
        raise
    except FileNotFoundError:
        logger.error(f"File not found: {data_path}")
        raise
    
def preprocess_data(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Preprocess the data."""
    try:
        df.drop(columns=['Unnamed: 2','Unnamed: 3','Unnamed: 4'], inplace=True)
        df.rename(columns={'v1': 'target_column','v2': 'text_column'}, inplace=True)
        logger.debug("Data preprocessing completed successfully.")
        return df
    except KeyError as e:
        logger.error(f"Missing column in the dataframe: {e}")
        raise
    except Exception as e:
        logger.error(f"Error occurred while preprocessing data: {e}")
        raise
    
def save_data(data_path: str,train_data: pd.DataFrame,test_data: pd.DataFrame) -> None:
    """Save the train and test data to CSV files."""
    try:
        raw_data_path=os.path.join(data_path,'raw')
        os.makedirs(raw_data_path,exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path,'train.csv'),index=False)
        test_data.to_csv(os.path.join(raw_data_path,'test.csv'),index=False)
        logger.debug(f"Train and Test data saved successfully to {raw_data_path}")
    except Exception as e:
        logger.error(f"Error occurred while saving data: {e}")
        raise
    
def main():
    try:
        params=load_params(params_path='params.yaml')
        test_size = params['data_ingestion']['test_size']
        
       
        data_path="https://raw.githubusercontent.com/vikashishere/Datasets/refs/heads/main/spam.csv"
        df=load_data(data_path=data_path)
        final_df=preprocess_data(df=df,target_column='v1')
        train_data, test_data = train_test_split(final_df, test_size=test_size, random_state=42)
        save_data(data_path='./data', train_data=train_data, test_data=test_data)
    except Exception as e:
        logger.error(f"Error occurred in main function: {e}")
        print(f"Error occurred in main function: {e}")
        
if __name__ == "__main__":
    main()