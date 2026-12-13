from tokenizers import Tokenizer
import pandas as pd
import soundfile as sf
import torchaudio
import torch
import csv
import special_tokens
import os
import HP

def prepare_mel_spectogram(filename):
    # torchaudio.load returns float32 audio as (channels, frames), so no transpose is needed
    audio, samplerate = torchaudio.load(filename)

    # Resample to 16 kHz
    if samplerate != HP.SAMPLE_RATE:
        audio = torchaudio.functional.resample(
            audio, orig_freq=samplerate, new_freq=HP.SAMPLE_RATE
        )

    # This requires (channels, frames)
    audio_mel_spectogram = mel_transform(audio)

    # Convert to log scale
    audio_mel_spectogram = torch.log10(torch.clamp(audio_mel_spectogram, min=1e-5))

    # This returns (channels, n_mels, time)
    return audio_mel_spectogram

def text_transform( text):
    ids = tokenizer.encode(text).ids
    ids = ids + [eos_id]
    return torch.tensor(ids, dtype=torch.long)

data_path = HP.DATA_DIR
tokenizer_path = f'{HP.SCRIPT_DIR}/bpe_tokenizer.json'
preprocess_path = f"{data_path}/preprocessed/{HP.PREPROCESS_DATA_FOLDER}"
samplerate = HP.SAMPLE_RATE
n_fft = HP.N_FFT
win_length= HP.WIN_LENGTH
hop_length= HP.HOP_LENGTH
mel_number = HP.MEL_SIZE
tokenizer = Tokenizer.from_file(tokenizer_path)
eos_id = tokenizer.token_to_id(special_tokens.EOS_TOKEN)
assert eos_id is not None

data = pd.read_csv(f'{data_path}/metadata.csv', sep="|", header=None, names=["filename", "text", "text_normalized"], quoting=csv.QUOTE_NONE)

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=samplerate, n_fft=n_fft, win_length=win_length,
    hop_length=hop_length, f_min=0, f_max=8000, n_mels=mel_number,
    power=1.0,            # magnitude, not power
    norm='slaney', mel_scale='slaney',
    center=False)

force = True
if not os.path.exists(preprocess_path) or force:
    os.makedirs(preprocess_path, exist_ok=True)
    for i in range(len(data)):
        filename, text, text_normalized = data.iloc[i]
        raw_filename = filename
        filename = f'{data_path}/wavs/{filename}.wav'

        audio_spectrogram = prepare_mel_spectogram(filename)

        text_tensor = text_transform(text_normalized)
        torch.save({"text_tensor": text_tensor, "mel": audio_spectrogram}, f"{preprocess_path}/{raw_filename}.pt")

        print(f"Saved {i} / {len(data)}")