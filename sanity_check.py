import sys, json
import torch
import soundfile as sf
from pathlib import Path
import speech_dataset, HP
import math

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data/LJSpeech-1.1"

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
device = "cuda" if torch.cuda.is_available() else "cpu"

# Step 1: build the empty network from the config
with open(PRETRAINED / "config.json") as f:
    h = AttrDict(json.load(f))
generator = Generator(h).to(device)

# Step 2: load the trained weights into it
ckpt = torch.load(PRETRAINED / "generator_v1", map_location=device)
generator.load_state_dict(ckpt["generator"])

generator.eval()
generator.remove_weight_norm()

# --- mel straight from your dataset ---
dataset = speech_dataset.SpeechDataset(f"{DATA_DIR}", f"{SCRIPT_DIR}/bpe_tokenizer.json")
audio_spectogram, _ = dataset[0]
mel = audio_spectogram.reshape(1, 80, -1).float().to(device)   # (1, 80, T)

mel *= math.log(10)
print("mel range:", mel.min().item(), mel.max().item())

sys.path.append(str(SCRIPT_DIR / "hifi-gan"))   # the cloned repo, for meldataset.py
from hifigan.meldataset import mel_spectrogram

wav, sr = sf.read(DATA_DIR / "wavs/LJ001-0001.wav")   # any LJSpeech file
assert sr == 22050
wav = torch.FloatTensor(wav).unsqueeze(0)

ref_mel = mel_spectrogram(wav, h.n_fft, h.num_mels, h.sampling_rate,
                          h.hop_size, h.win_size, h.fmin, h.fmax).to(device)
print("ref mel range:", ref_mel.min().item(), ref_mel.max().item())

with torch.no_grad():
    ref_audio = generator(ref_mel).squeeze().cpu().numpy()
sf.write("ref_test.wav", ref_audio, h.sampling_rate, subtype="PCM_16")

with torch.no_grad():
    audio = generator(mel).squeeze().cpu().numpy()   # float, roughly [-1, 1]

sf.write("ground_truth_test.wav", audio, h.sampling_rate, subtype="PCM_16")