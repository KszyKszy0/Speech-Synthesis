import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

import HP
from hifigan.hifigan_models import Generator


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


SCRIPT_DIR = Path(__file__).resolve().parent
PRETRAINED = SCRIPT_DIR / "pretrained_models"
OUT_DIR = SCRIPT_DIR / "mel_tests"
OUT_DIR.mkdir(exist_ok=True)

# ---- settings (the pretrained HiFi-GAN expects exactly these) ----
samplerate = 22050
n_fft = 2048
win_length = 2048
hop_length = 256
mel_number = 80
f_min = 0
f_max = 8000

wav_path = f"{HP.DATA_DIR}/wavs/LJ001-0001.wav"
tag = f"{samplerate}_{n_fft}_{win_length}_{hop_length}_{mel_number}"

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=samplerate, n_fft=n_fft, win_length=win_length,
    hop_length=hop_length, f_min=f_min, f_max=f_max, n_mels=mel_number,
    power=1.0, norm="slaney", mel_scale="slaney", center=False)


def prepare_mel_spectrogram(filename, pad=True):
    audio, sr = sf.read(filename, always_2d=True, dtype="float32")
    if sr != samplerate:
        raise ValueError(f"File has {sr} Hz, expected {samplerate} Hz")
    audio = torch.from_numpy(audio).transpose(0, 1)[:1]  # (1, frames), mono

    if pad:  # same reflect padding as the original HiFi-GAN, keeps length aligned
        p = (n_fft - hop_length) // 2
        audio = F.pad(audio.unsqueeze(0), (p, p), mode="reflect").squeeze(0)

    mel = mel_transform(audio)                     # (1, n_mels, time), linear magnitude
    return torch.log10(torch.clamp(mel, min=1e-5))  # log10 mel, like your training data


# ---- 1. mel + plot ----
mel_log10 = prepare_mel_spectrogram(wav_path)       # (1, 80, T)

# approximate centre frequency of each mel filter (peak bin of each filter)
fb = torchaudio.functional.melscale_fbanks(
    n_freqs=n_fft // 2 + 1, f_min=f_min, f_max=f_max, n_mels=mel_number,
    sample_rate=samplerate, norm="slaney", mel_scale="slaney")
centre_hz = fb.argmax(dim=0).float() * samplerate / n_fft   # (n_mels,)

duration = mel_log10.shape[-1] * hop_length / samplerate
fig, ax = plt.subplots(figsize=(10, 4))
im = ax.imshow(mel_log10[0].numpy(), origin="lower", aspect="auto",
               extent=[0, duration, 0, mel_number])
ticks = list(range(0, mel_number, 10)) + [mel_number - 1]
ax.set_yticks(ticks)
ax.set_yticklabels([f"{centre_hz[i]:.0f}" for i in ticks])
ax.set_xlabel("Time [s]")
ax.set_ylabel("Frequency [Hz] (mel filter centre)")
fig.colorbar(im, ax=ax, label="log10 magnitude")
fig.tight_layout()
fig.savefig(OUT_DIR / f"{tag}.png")
plt.close(fig)

# ---- 2. vocoder ----
with open(PRETRAINED / "config.json") as f:
    h = AttrDict(json.load(f))
generator = Generator(h).to("cpu")
ckpt = torch.load(PRETRAINED / "generator_v1", map_location="cpu")
generator.load_state_dict(ckpt["generator"])
generator.eval()
generator.remove_weight_norm()

mel_for_vocoder = mel_log10 * math.log(10)   # HiFi-GAN expects natural log

with torch.no_grad():
    audio = generator(mel_for_vocoder).squeeze().cpu().numpy()

sf.write(OUT_DIR / f"{tag}.wav", audio, h.sampling_rate, subtype="PCM_16")
print(f"Saved {tag}.png and {tag}.wav in {OUT_DIR}")