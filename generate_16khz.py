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

matplotlib.use('TkAgg')
hifi_gan = HIFIGAN.from_hparams(source="speechbrain/tts-hifigan-libritts-16kHz", savedir="pretrained_models/tts-hifigan-libritts-16kHz")

model = speech_model.SpeechSynthesisModel()

model_name = f"{HP.MODEL_SAVE_PATH}/model_018.pth"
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

from contextlib import contextmanager

@contextmanager
def record_attention(transformer):
    torch.backends.mha.set_fastpath_enabled(False)   # the shortcut would skip our code
    store = [[] for _ in transformer.layers]

    for i, layer in enumerate(transformer.layers):
        def wrapped(*args, _orig=layer.self_attn.forward, _i=i, **kwargs):
            kwargs["need_weights"] = True
            out, w = _orig(*args, **kwargs)          # w: (batch, from, to), heads averaged
            store[_i].append(w[0, -1].detach().cpu())  # only the newest position
            return out, w
        layer.self_attn.forward = wrapped

    try:
        yield store
    finally:                                         # undo everything
        for layer in transformer.layers:
            del layer.self_attn.forward
        torch.backends.mha.set_fastpath_enabled(True)

sample_id = input("Sample id: ")
path = f"{HP.DATA_DIR}/preprocessed/{HP.PREPROCESS_DATA_FOLDER}/{sample_id}.pt"
data = torch.load(path, map_location="cpu")
real = data["mel"].squeeze(0) 
text = data["text_tensor"].unsqueeze(0).to(HP.DEVICE)
teacher = data["mel"].transpose(1, 2).to(HP.DEVICE)   # (1, T, 80)
runs = {"free": {}, "no_noise": {"use_mean": True}, "teacher": {"teacher_mels": teacher}}

with torch.no_grad():                           # we're not training
    pred = model.infer(text, empty_prompt)      # (1, T, 80)
pred = pred.squeeze(0).transpose(0, 1).cpu()    # -> (80, T)

out = f"inspect/{sample_id}"
os.makedirs(out, exist_ok=True)

def save_audio(mel, name):
    wav = hifi_gan.decode_batch(mel.unsqueeze(0) * np.log(10))  # log10 -> ln
    torchaudio.save(f"{out}/{name}.wav", wav.squeeze(1).cpu(), 16000)

save_audio(real, "real")
save_audio(pred, "pred")

def show(ax, mel, title, **style):
    img = ax.imshow(mel.numpy(), origin="lower", aspect="auto", **style)
    # origin="lower": low pitch at the bottom
    # aspect="auto": stretch to fill the chart
    ax.set_title(title)
    ax.set_xlabel("time (frames)")
    ax.set_ylabel("mel band")
    plt.colorbar(img, ax=ax)    # legend: color -> number

_, wp = librosa.sequence.dtw(real.numpy(), pred.numpy())
wp = wp[::-1].copy()                # path comes out backwards
real_al = real[:, wp[:, 0]]
pred_al = pred[:, wp[:, 1]]
diff = pred_al - real_al            # + too loud, - too quiet

fig, axes = plt.subplots(5, 1, figsize=(12, 18))   # 5 charts, stacked

same = dict(vmin=-5, vmax=1)        # same colors = fair comparison
show(axes[0], real, "Real", **same)
show(axes[1], pred, "Predicted", **same)
show(axes[2], diff, "Predicted - Real (aligned)",
     cmap="RdBu_r", vmin=-1.5, vmax=1.5)   # red +, white 0, blue -

axes[3].plot(diff.abs().mean(dim=0))   # average over bands
axes[3].set_title("WHEN is it wrong? (error per aligned frame)")

axes[4].plot(diff.mean(dim=1))         # average over time
axes[4].set_title("WHICH pitches are wrong? (bias per mel band)")

fig.tight_layout()                     # stop labels overlapping
fig.savefig(f"{out}/compare.png", dpi=120)
plt.close(fig)

for name, m in [("real", real), ("pred", pred)]:
    print(name, tuple(m.shape), f"min={m.min().item():.2f} max={m.max().item():.2f} mean={m.mean().item():.2f}")

for name, settings in runs.items():
    torch.manual_seed(0)                     # repeatable results
    log = defaultdict(list)
    mel = model.infer(text, empty_prompt, log=log, **settings)

    fig, axes = plt.subplots(4, 1, figsize=(12, 12))
    show(axes[0], mel.squeeze(0).T.cpu(), name, vmin=-5, vmax=1)
    for ax, key in zip(axes[1:], ["sigma", "stop", "change"]):
        ax.plot(log[key])
        ax.set_title(key)
    fig.tight_layout()
    fig.savefig(f"{out}/{name}.png")
    plt.close(fig)

with record_attention(model.transformer) as store:
    model.infer(text, empty_prompt, teacher_mels=teacher)

n_text = text.size(1)
tokens = [tokenizer.id_to_token(t) for t in text[0].tolist()]

for i, rows in enumerate(store):                     # one picture per layer
    to_text = torch.stack([w[:n_text] for w in rows])        # (steps, tokens)
    share = to_text.sum(dim=1)                               # attention spent on text
    uniform = [n_text / len(w) for w in rows]                # if it looked everywhere equally

    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 10))
    a.imshow(to_text.T.numpy(), origin="lower", aspect="auto")
    a.set_yticks(range(n_text), tokens, fontsize=6)
    a.set_title(f"layer {i}: which token is it reading?")
    b.plot(share, label="on text")
    b.plot(uniform, "--", label="uniform")
    b.set_xlabel("step")
    b.legend()
    fig.tight_layout()
    fig.savefig(f"{out}/attn_layer{i}.png")
    plt.close(fig)