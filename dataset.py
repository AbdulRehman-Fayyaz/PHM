import numpy as np  # Supplies arrays and math functions for creating sample vibration signals.
import pandas as pd  # Organizes the calculated measurements into a table and saves it as a CSV file.
from scipy.stats import kurtosis  # Calculates a measure of how much a signal contains sharp spikes.
from scipy.signal import butter, filtfilt, hilbert  # Filters signals and extracts the shape of their vibration bursts.

fs = 20000  # Sets the sampling rate to 20,000 measurements per second.
t = np.arange(0, 0.5, 1/fs)  # Creates sample times for a half-second recording.
rng = np.random.default_rng(0)  # Makes the random noise repeatable each time this script runs.
b, a = butter(4, [2000, 4000], btype="bandpass", fs=fs)  # Builds a filter that keeps vibration from 2,000 to 4,000 Hz.

def make_signal(kind):  # Creates one example bearing signal for the requested health condition.
    noise = rng.uniform(0.15, 0.35)  # Chooses the amount of background noise for this example.
    x = 0.5*np.sin(2*np.pi*30*t) + noise*rng.standard_normal(t.size)  # Starts with shaft vibration and random noise.
    if kind == "healthy":  # Healthy signals have no added fault knocks.
        return x  # Gives the healthy signal back without adding any knocks.
    rate = 100 if kind == "outer" else 160  # Uses 100 knocks/s for an outer fault and 160 knocks/s otherwise.
    strength = rng.uniform(0.5, 2.0)  # Varies knock strength to make the examples less identical.
    for start in np.arange(0, t[-1], 1/rate):  # Places knocks at regular intervals for this fault type.
        idx = (t >= start) & (t < start + 0.005)  # Finds the samples belonging to this short knock.
        tau = t[idx] - start  # Measures time since the start of this knock.
        amp = strength  # Begins with the selected knock strength.
        if kind == "inner":  # Inner faults change strength as the shaft rotates.
            amp *= 0.6 + 0.4*np.cos(2*np.pi*30*start)  # Varies the knock strength with the 30 Hz shaft rotation.
        x[idx] += amp*np.exp(-800*tau)*np.sin(2*np.pi*3000*tau)  # Adds a fast vibration that fades after the knock.
    return x  # Gives back the completed faulty signal.

def env_peak(x, target):  # Measures envelope strength near a target knock rate, such as 100 or 160 Hz.
    env = np.abs(hilbert(filtfilt(b, a, x)))  # Filters out other frequencies and traces the vibration's outline.
    env -= env.mean()  # Removes the average value so it does not affect the frequency measurements.
    E = np.abs(np.fft.rfft(env)) / len(env) * 2  # Converts the envelope into frequency strengths.
    f = np.fft.rfftfreq(len(env), 1/fs)  # Finds the frequency represented by each strength value.
    m = (f > target-5) & (f < target+5)  # Selects frequencies within 5 Hz of the requested target.
    return E[m].max()  # Returns the strongest selected frequency strength.

def features(x):  # Turns one vibration signal into numbers that describe its shape and size.
    rms = np.sqrt(np.mean(x**2))  # Measures the signal's typical size (root-mean-square).
    peak = np.max(np.abs(x))  # Finds the largest vibration, ignoring whether it points up or down.
    return {"rms": rms, "peak": peak, "crest": peak/rms,  # Stores signal size and how large its peak is relative to RMS.
            "kurtosis": kurtosis(x, fisher=False),  # Stores a measure that grows when the signal has sharp spikes.
            "env_100Hz": env_peak(x, 100),  # Stores vibration-envelope strength near the outer-fault knock rate.
            "env_160Hz": env_peak(x, 160)}  # Stores vibration-envelope strength near the inner-fault knock rate.

rows = []  # Makes an empty list that will hold measurements for every generated signal.
for kind in ["healthy", "outer", "inner"]:  # Creates examples for healthy bearings and two fault types.
    for i in range(100):  # Makes 100 different examples of each condition.
        f = features(make_signal(kind))  # Creates one signal and calculates its measurements.
        f["label"] = kind  # Adds the known condition so the model can learn the correct answer.
        rows.append(f)  # Adds this example's measurements to the growing dataset.

df = pd.DataFrame(rows)  # Turns all collected examples into a table, with one example per row.
df.to_csv("bearing_features.csv", index=False)  # Saves the table beside this script without row-number labels.
print(df.shape)  # Prints how many examples and measurement columns are in the table.
print(df.groupby("label").mean().round(3))  # Prints the average measurements for each condition, rounded to 3 decimals.
