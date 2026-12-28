import HP
import warnings
import os

def get_model_number(file):
    return file[-8:-4]

def get_latest_model_filename():
    files_list = os.listdir(HP.MODEL_SAVE_PATH)
    if len(files_list) == 0:
        warnings.warn("No saved models found, starting training proccess from scratch.", UserWarning)
        return
        
    files_list.sort(key=get_model_number, reverse=True)

    latest_filename = files_list[0] 

    return latest_filename, get_model_number(latest_filename)