# Prognostics and Health Management

Prognostics and Health Management (PHM) uses measurements from a machine to understand its condition and help identify problems before they cause unexpected failures. The Python examples in this folder create simulated bearing vibration, measure it, and train a model to recognize bearing conditions.

## Python files

- **`signals.py`** — Creates example healthy and faulty vibration signals, prints simple measurements (RMS and kurtosis), and displays the signals in plots. It creates its own sample data, so it does not need an input file. It does not save a file.
- **`frequency.py`** — Creates healthy and faulty example signals, examines their frequency content and vibration envelopes, and displays four comparison plots. It creates its own sample data, so it does not need an input file. It does not save a file.
- **`dataset.py`** — Generates simulated signals for healthy bearings, outer faults, and inner faults. It calculates six measurements for each signal and saves 300 labeled examples to `bearing_features.csv` in the current folder. Run this before `train_model.py`.
- **`train_model.py`** — Reads `bearing_features.csv`, trains and tests models that predict a bearing condition from the measurements, and prints model accuracy, a table of guesses, and feature importance. It needs the CSV created by `dataset.py` and prints results to the terminal; it does not save a model file.

## Typical order

Run `dataset.py` first to create `bearing_features.csv`, then run `train_model.py` to train and evaluate the classifier. `signals.py` and `frequency.py` are separate demonstrations that create and display their own example signals.

The scripts expect to be run with this folder as the current working folder. Their Python libraries are listed in `requirements.txt`.
