from torch.utils.data import Dataset
import pandas as pd
import csv
import torch
import HP

class SpeechDataset(Dataset):
    def __init__(self, data_path, limit=0):
        super().__init__()

        self.limit = limit
        data = pd.read_csv(f'{data_path}/metadata.csv', sep="|", header=None, names=["filename", "text", "text_normalized"], quoting=csv.QUOTE_NONE)
        self.data = f"{data_path}/preprocessed/{HP.PREPROCESS_DATA_FOLDER}/" + data["filename"] + ".pt"

    def __len__(self):
        if self.limit == 0:
            return len(self.data)
        else:
            return self.limit

    def __getitem__(self, index):
        item = torch.load(self.data.iloc[index])

        # (channels, n_mels, time), (seq_length)
        return (item['mel'], item['text_tensor'])