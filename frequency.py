import numpy as np  # Supplies arrays and math functions for processing the example signals.
import matplotlib.pyplot as plt  # Draws the signals and their frequency plots.
from scipy.signal import butter, filtfilt, hilbert  # Filters vibration and helps extract its repeating envelope.

# Create the same sample healthy and faulty signals used in the earlier example.
fs = 20000  # Sets the sampling rate to 20,000 measurements per second.
t = np.arange(0, 1.0, 1/fs)  # Creates sample times for a one-second recording.
rng = np.random.default_rng(42)  # Makes the random noise repeatable each time this script runs.
healthy = 0.5*np.sin(2*np.pi*30*t) + 0.2*rng.standard_normal(t.size)  # Models steady shaft motion plus background noise.
faulty = healthy.copy()  # Starts the faulty example as a copy of the healthy one.
for start in np.arange(0, 1.0, 1/100):  # Places 100 knocks per second into the faulty example.
    idx = (t >= start) & (t < start + 0.005)  # Selects the samples in the first 0.005 seconds of a knock.
    tau = t[idx] - start  # Measures time from the start of this knock.
    faulty[idx] += 2.0*np.exp(-800*tau)*np.sin(2*np.pi*3000*tau)  # Adds a fast vibration that fades away.

# These helper functions convert a vibration into frequency information.
def spectrum(x):  # Finds how much of each frequency is present in a signal.
    X = np.abs(np.fft.rfft(x)) / len(x) * 2  # Converts the signal to positive-frequency strengths and scales them.
    f = np.fft.rfftfreq(len(x), 1/fs)  # Finds the frequency represented by each strength value.
    return f, X  # Gives back the frequency values and their strengths.

def envelope_spectrum(x):  # Finds repeating knock rates using the outline of the high-frequency vibration.
    b, a = butter(4, [2000, 4000], btype="bandpass", fs=fs)  # Builds a filter that keeps the 2,000-4,000 Hz vibration.
    env = np.abs(hilbert(filtfilt(b, a, x)))  # Filters the signal and traces the outline of its vibration bursts.
    env -= env.mean()  # Removes the average value before measuring the envelope frequencies.
    return spectrum(env)  # Gives back the envelope's frequencies and their strengths.

# Find the strongest envelope frequency between 10 and 500 Hz for each example.
for name, x in [("Healthy", healthy), ("Faulty", faulty)]:  # Checks both signals and gives each a readable name.
    f, E = envelope_spectrum(x)  # Calculates frequencies and strengths from the signal's envelope.
    m = (f > 10) & (f < 500)  # Selects only frequencies between 10 and 500 Hz.
    print(f"{name}: envelope peak at {f[m][np.argmax(E[m])]:.0f} Hz, "  # Reports the frequency with the greatest strength.
          f"height {E[m].max():.3f}")  # Adds the strength of that frequency to the printed result.

# Compare ordinary vibration frequencies with the envelope frequencies in four plots.
fig, ax = plt.subplots(2, 2, figsize=(12, 7))  # Creates two rows of plots, one column per bearing condition.
for col, (name, x, c) in enumerate([("Healthy", healthy, "#6764f6"),  # Pairs the healthy signal with its name and color.
                                     ("Faulty", faulty, "#FF000F")]):  # Pairs the faulty signal with its name and color.
    f, X = spectrum(x)  # Calculates the original vibration's frequency strengths.
    ax[0, col].plot(f, X, color=c); ax[0, col].set_xlim(0, 5000)  # Draws ordinary frequencies up to 5,000 Hz.
    ax[0, col].set_title(f"{name}: normal FFT")  # Labels this plot as the ordinary frequency view.
    f, E = envelope_spectrum(x)  # Calculates the frequency strengths of the vibration envelope.
    ax[1, col].plot(f, E, color=c); ax[1, col].set_xlim(0, 500)  # Draws envelope frequencies up to 500 Hz.
    ax[1, col].set_ylim(0, 0.4)  # Uses the same vertical scale for both envelope plots.
    ax[1, col].set_title(f"{name}: envelope spectrum")  # Labels this plot as the envelope frequency view.
    ax[1, col].set_xlabel("Frequency [Hz]")  # Labels the horizontal axis with frequency units.
plt.tight_layout()  # Adjusts spacing so the plot labels do not overlap.
plt.show()  # Opens all four plots on screen.
