import numpy as np  # Provides arrays and the math tools used to build the sample signals.
import matplotlib.pyplot as plt  # Draws the signals so they can be compared visually.
from scipy.stats import kurtosis  # Measures how strongly a signal is shaped by occasional large spikes.

fs = 20000  # Samples are taken 20,000 times each second; this is the sampling rate.
t = np.arange(0, 1.0, 1/fs)  # Creates the time of each sample during a one-second recording.
rng = np.random.default_rng(42)  # Creates repeatable random noise so each run gives the same example.

# A healthy bearing is represented by steady shaft vibration plus a little random background noise.
healthy = 0.5*np.sin(2*np.pi*30*t) + 0.2*rng.standard_normal(t.size)  # Makes a 30 Hz vibration with added noise.

# The faulty example starts with the same healthy vibration and adds short knocks.
faulty = healthy.copy()  # Copies the healthy signal so adding knocks does not change the original.
for start in np.arange(0, 1.0, 1/100):  # Places one knock every 1/100 of a second (100 knocks per second).
    idx = (t >= start) & (t < start + 0.005)  # Selects the samples in the first 0.005 seconds of this knock.
    tau = t[idx] - start  # Measures time from the beginning of the current knock.
    faulty[idx] += 2.0*np.exp(-800*tau)*np.sin(2*np.pi*3000*tau)  # Adds a fast vibration that fades away.

# Calculate two simple numbers that can help compare the health signals.
for name, x in [("Healthy", healthy), ("Faulty", faulty)]:  # Checks each signal and gives it a readable name.
    rms = np.sqrt(np.mean(x**2))  # Calculates the typical signal size, called root-mean-square (RMS).
    kurt = kurtosis(x, fisher=False)  # Measures how strongly the signal contains sharp spikes.
    print(f"{name}: RMS = {rms:.3f}, Kurtosis = {kurt:.2f}")  # Prints both measurements with rounded values.

# Draw only the first 0.1 seconds to make the individual vibrations easier to see.
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)  # Creates two stacked plots with a shared time axis.
ax[0].plot(t, healthy, color="#6764f6"); ax[0].set_title("Healthy bearing")  # Draws and labels the healthy signal.
ax[1].plot(t, faulty, color="#FF000F");  ax[1].set_title("Faulty bearing")  # Draws and labels the faulty signal.
ax[1].set_xlim(0, 0.1); ax[1].set_xlabel("Time [s]")  # Zooms both plots to 0.1 seconds and labels the time axis.
plt.tight_layout()  # Adjusts spacing so the plot labels do not overlap.
plt.show()  # Opens the plots on screen.
