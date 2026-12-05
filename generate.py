import torch
import numpy as np

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

from pathlib import Path
import special_tokens
import speech_model
import HP
import os
from tokenizers import Tokenizer
import soundfile as sf
from speechbrain.inference.vocoders import HIFIGAN
import json
import torch
from pathlib import Path
from hifigan.hifigan_models import Generator

class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self

SCRIPT_DIR = Path(__file__).resolve().parent
PRETRAINED = SCRIPT_DIR / "pretrained_models"

def get_model_number(file):
    return file[-7:-4]

def load_model(model_num = None):
    global model
    files_list = os.listdir(MODEL_SAVE_PATH)
    files_list.sort(key=get_model_number, reverse=True)

    if model_num is None:
        checkpoint_path = f'{MODEL_SAVE_PATH}/{files_list[0]}'
    else:
        checkpoint_path = f'{MODEL_SAVE_PATH}/model_{model_num}.pth'
    checkpoint = torch.load(checkpoint_path)

    model.load_state_dict(checkpoint['model'])
    print(f"Loaded model {checkpoint_path}")


# DIR SETUP
# Absolute path to the directory containing this script
SCRIPT_DIR = Path(__file__).resolve().parent
# Now build all data paths from that, regardless of where you run from
DATA_DIR = SCRIPT_DIR / "data/LJSpeech-1.1"
MODEL_SAVE_PATH = f'{SCRIPT_DIR}/{HP.SAVEPATH}'

# DEVICE 
device = 'cuda' if HP.DEVICE == 'cuda' else 'cpu'

# MODEL INITIALIZATION
model = speech_model.SpeechSynthesisModel(
    r=HP.REDUCE_FACTOR,
    embedding_size=HP.EMBEDDING_SIZE,
    mlp_hidden_size=HP.MLP_HIDDEN_SIZE,
    dropout_rate=HP.DROPOUT_RATE,
    attention_heads=HP.ATTENTION_HEADS,
    transformer_hidden=HP.TRANSFORMER_HIDDEN,
    transformer_dropout=HP.TRANSFORMER_DROPOUT,
    transformer_layers=HP.TRANSFORMER_LAYERS,
    mlp_lsm_hidden_size=HP.MLP_LSM_HIDDEN_SIZE,
    conv_size=HP.CONV_SIZE,
    conv_dropout_rate=HP.CONV_DROPOUT_RATE,
    mel_size=HP.MEL_SIZE
).to(device).eval()

load_model()
tokenizer = Tokenizer.from_file(f'{SCRIPT_DIR}/bpe_tokenizer.json')

def text_transform(text):
    ids = tokenizer.encode(text).ids
    ids = ids + [special_tokens.EOS_ID]
    return torch.tensor(ids, dtype=torch.long)

txt = input("Printing, in the only sense with which we are at present concerned, differs from most if not from all the arts and crafts represented in the Exhibition")
text_tensor = text_transform(txt).unsqueeze(0).to(device)
mel_channels = 80
empty_prompt = torch.zeros(1, 0, mel_channels).to(device)   # fine, 0-length is fine — infer pads it

y_second = model.infer(text_tensor, empty_prompt)

# HiFi-GAN input is (n_mels, T)
mel = y_second.squeeze(0).transpose(0, 1)  
mel = mel * np.log(10)

# Step 1: build the empty network from the config
with open(PRETRAINED / "config.json") as f:
    h = AttrDict(json.load(f))
generator = Generator(h).to(device)

# Step 2: load the trained weights into it
ckpt = torch.load(PRETRAINED / "generator_v1", map_location=device)
generator.load_state_dict(ckpt["generator"])

generator.eval()
generator.remove_weight_norm()

with torch.no_grad():
    audio = generator(mel).squeeze().cpu().numpy()   # float, roughly [-1, 1]

sf.write("ground_truth_test.wav", audio, h.sampling_rate, subtype="PCM_16")