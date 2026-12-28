import torch
from speechbrain.inference.vocoders import HIFIGAN
import speech_model
import HP
from tokenizers import Tokenizer
import special_tokens
import torchaudio
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib
import librosa
from collections import defaultdict
import helper_functions as HF

matplotlib.use('TkAgg')
hifi_gan = HIFIGAN.from_hparams(source="speechbrain/tts-hifigan-libritts-16kHz", savedir="pretrained_models/tts-hifigan-libritts-16kHz")

model = speech_model.SpeechSynthesisModel()

latest_filename, latest_number = HF.get_latest_model_filename()

model_name = f"{HP.MODEL_SAVE_PATH}/{latest_filename}"
model.load_state_dict(torch.load(model_name)['model'])
model = model.to(HP.DEVICE)

tokenizer_path = f'{HP.SCRIPT_DIR}/bpe_tokenizer.json'
tokenizer = Tokenizer.from_file(tokenizer_path)
eos_id = tokenizer.token_to_id(special_tokens.EOS_TOKEN)
assert eos_id is not None
mel_channels = 80
empty_prompt = torch.zeros(1, 0, mel_channels).to(HP.DEVICE)

def text_transform(text):
    ids = tokenizer.encode(text).ids
    ids = ids + [eos_id]
    return torch.tensor(ids, dtype=torch.long)

prompt = input("What to generate: ")

with torch.no_grad():                           # we're not training
    pred, attention = model.infer(text_transform(prompt).unsqueeze(0).to(HP.DEVICE), empty_prompt)      # (1, T, 80)
pred = pred.squeeze(0).transpose(0, 1).cpu()    # -> (80, T)

out = f"inspect/{prompt}_{latest_number}"
os.makedirs(out, exist_ok=True)

def save_audio(mel, name):
    wav = hifi_gan.decode_batch(mel.unsqueeze(0) * np.log(10))  # log10 -> ln
    torchaudio.save(f"{out}/{name}.wav", wav.squeeze(1).cpu(), 16000)

save_audio(pred, "pred")