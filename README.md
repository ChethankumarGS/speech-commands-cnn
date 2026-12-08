# speech-commands-cnn

A small PyTorch keyword-spotting classifier. It recognises 8 spoken words
(down, go, left, no, right, stop, up, yes) from 1-second 16 kHz clips.
Built end to end: feature extraction, training, evaluation, error analysis, tests.
Trains on a 2-core CPU in about 90 seconds.

## Data
[Mini Speech Commands](https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip)
(a free subset of Google's Speech Commands v0.02, 8,000 clips, 1,000 per word).
Not included in this repo. Download and unzip into `data/`:

    mkdir -p data && cd data
    curl -LO https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip
    unzip -q mini_speech_commands.zip && cd ..

## Method
- Features (`kws/features.py`): 40-band log-mel spectrogram from `torch.stft`
  (512 FFT, 160 hop), mel filterbank written in numpy, per-clip normalisation.
- Model (`kws/model.py`): 4 conv blocks (Conv, BatchNorm, ReLU, MaxPool) with global
  average pooling and a linear head, 79,672 parameters.
- Training (`kws/train.py`): AdamW, one-cycle LR, label smoothing 0.05, 14 epochs.
  Augmentation: random time shift, one time mask and one frequency mask per clip.
- Split (`kws/data.py`): 80/10/10 by **speaker** (hash of the speaker id in the file
  name), so no voice is in more than one split. The checkpoint with the best validation
  accuracy is kept.

## Results (one run, seed 0, reproduced by the commands below)
Test set, 806 clips from speakers not seen in training: **accuracy 93.9%**.
Best validation accuracy 95.4%. The training log, per-epoch history and test results are in `artifacts/`.

| word | recall |
|---|---|
| down | 0.888 |
| go | 0.885 |
| left | 0.980 |
| no | 0.958 |
| right | 0.927 |
| stop | 0.950 |
| up | 0.959 |
| yes | 0.979 |

Error analysis (`artifacts/test_results.json` has the full confusion matrix):
- Weakest words are "down" and "go". The most common confusions are down to no (6),
  down to go (4), and go to no (4). These words share a similar vowel or onset in
  short, noisy clips.
- "right" to "left" (3) is the main confusion among the direction words.
- Not tested: noisy real-world audio, other accents beyond what the dataset covers,
  words outside the 8 classes (the model has no "unknown" class and will always pick one).
- One seed only, so differences of 1 to 2 points between runs should not be over-read.

## Run
    pip install -r requirements.txt
    python -m kws.train --data data/mini_speech_commands --epochs 14
    python -m kws.evaluate --data data/mini_speech_commands
    python -m kws.predict some_clip.wav     # needs artifacts/best.pt, created by train
    pytest -q

The trained weights (`artifacts/best.pt`, 328 KB) are not in this repo; run the train command above to create them (about 90 seconds on 2 CPU cores).
Training results can differ slightly across PyTorch versions and CPUs.
