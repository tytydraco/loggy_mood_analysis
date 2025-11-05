import os
import base64
import gzip
import json
import datetime
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
from scipy.signal import find_peaks
import numpy as np
from numpy.fft import fft, fftfreq, ifft

CWD = os.path.dirname(os.path.realpath(__file__))
INPUT_FILE = f'{CWD}/input.txt'
JSON_FILE = f'{CWD}/list.json'
AVERAGES_FILE = f'{CWD}/averages.json'

if not os.path.exists(INPUT_FILE):
    print('input.txt does not exist.')
    exit(1)

with open(INPUT_FILE, 'r') as f:
    contents = f.read()

contents_base64_decoded = base64.b64decode(contents)
contents_gzip_deflated = gzip.decompress(contents_base64_decoded)
list_json = json.loads(contents_gzip_deflated)

with open(JSON_FILE, 'w') as f:
    json_pretty = json.dumps(list_json, indent=4)
    f.write(json_pretty)

# ----- Parsing -----

list_title = list_json['name']

aggregates = {}

for entry in list_json['entries']:
    timestamp = entry['timestamp']
    rating = entry['rating']['value']

    dt = datetime.datetime.fromtimestamp(
        timestamp // 1000, tz=datetime.timezone.utc)
    start_of_day = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    timestamp_sot = int(start_of_day.timestamp() * 1000)

    if timestamp_sot not in aggregates:
        aggregates[timestamp_sot] = {'sum': 0, 'count': 0}

    aggregates[timestamp_sot]['sum'] += rating
    aggregates[timestamp_sot]['count'] += 1

# ----- Averaging -----

averages = {}
for timestamp_sot, stats in aggregates.items():
    averages[timestamp_sot] = stats['sum'] / stats['count']

with open(AVERAGES_FILE, 'w') as f:
    json_pretty = json.dumps(averages, indent=4)
    f.write(json_pretty)

# ----- Graphing -----

data_points = []
for timestamp_sot, rating in averages.items():
    date = datetime.datetime.fromtimestamp(
        timestamp_sot // 1000, tz=datetime.timezone.utc)
    pretty_date = date.strftime('%Y/%m/%d')
    data_points.append((timestamp_sot, rating, pretty_date))

data_points.sort(key=lambda x: x[0])

# Uncomment to take last 30 days
# data_points = data_points[-30:]

x_values = [x[0] for x in data_points]
y_values = [x[1] for x in data_points]
x_labels = [x[2] for x in data_points]

xy_spline = make_interp_spline(x_values, y_values)
smooth_x_values = np.linspace(min(x_values), max(x_values), 500)
smooth_y_values = xy_spline(smooth_x_values)

# ----- Fourier Analysis -----

# Convert timestamps to days since first data point for uniform sampling
first_timestamp = min(x_values)
x_days = np.array([(ts - first_timestamp) / (1000 * 60 * 60 * 24) for ts in x_values])
y_data = np.array(y_values)

# Number of data points
N = len(x_days)
# Calculate average sampling interval (days between samples)
if N > 1:
    time_diffs = np.diff(x_days)
    # Use median for more robust estimate, fallback to mean
    sampling_rate = np.median(time_diffs) if len(time_diffs) > 0 else np.mean(time_diffs)
else:
    sampling_rate = 1.0

# Perform FFT
fft_values = fft(y_data)
fft_frequencies = fftfreq(N, d=sampling_rate)

# Get magnitude of frequencies
fft_magnitude = np.abs(fft_values)
# Get phase
fft_phase = np.angle(fft_values)

# Find the strongest frequencies (excluding DC component)
# Sort by magnitude, but keep DC component (index 0) separate
magnitude_sorted_indices = np.argsort(fft_magnitude)[::-1]
# Exclude DC component (index 0) from top frequencies
magnitude_sorted_indices = magnitude_sorted_indices[magnitude_sorted_indices != 0]

# Number of top frequencies to use for extrapolation
NUM_TOP_FREQUENCIES = min(30, N // 2 - 1)  # Use top 30 or half of available frequencies

# Get top frequencies
top_frequency_indices = magnitude_sorted_indices[:NUM_TOP_FREQUENCIES]
top_frequencies = fft_frequencies[top_frequency_indices]
top_magnitudes = fft_magnitude[top_frequency_indices]
top_phases = fft_phase[top_frequency_indices]

# Create a filtered FFT with only top frequencies (plus DC component)
filtered_fft = np.zeros_like(fft_values, dtype=complex)
filtered_fft[0] = fft_values[0]  # Keep DC component
for idx in top_frequency_indices:
    filtered_fft[idx] = fft_values[idx]
    # Also include negative frequencies (for real signal reconstruction)
    if idx < N:
        filtered_fft[N - idx] = fft_values[N - idx]

# Reconstruct signal from filtered FFT
reconstructed_signal = np.real(ifft(filtered_fft))

# ----- Extrapolation using Fourier Components -----

DAYS_TO_EXTRAPOLATE = 30
# Extend time domain for extrapolation
future_days = np.arange(max(x_days), max(x_days) + DAYS_TO_EXTRAPOLATE, 0.5)
all_days_extended = np.concatenate([x_days, future_days])

# Reconstruct signal using top frequencies for extrapolation
# Start with DC component (mean value)
extrapolated_signal = np.full(len(all_days_extended), np.real(fft_values[0]) / N)

# Add top frequency components
for freq_idx in top_frequency_indices:
    # Skip DC component (already added)
    if freq_idx == 0:
        continue
    
    freq = fft_frequencies[freq_idx]
    # Get the complex amplitude from FFT
    complex_amp = fft_values[freq_idx]
    # For real signals, reconstruct using cosine with proper amplitude
    # The amplitude is 2 * |fft_values[k]| / N for k != 0, N/2
    if freq_idx == N // 2:
        amplitude = np.abs(complex_amp) / N
    else:
        amplitude = 2 * np.abs(complex_amp) / N
    phase = np.angle(complex_amp)
    
    # Reconstruct cosine component for all time points (including future)
    cosine_component = amplitude * np.cos(2 * np.pi * freq * all_days_extended + phase)
    extrapolated_signal += cosine_component

# Clamp extrapolated values to valid mood range [0, 4]
extrapolated_signal = np.clip(extrapolated_signal, 0, 4)

# Separate historical and future portions
extrapolated_historical = extrapolated_signal[:N]
extrapolated_future = extrapolated_signal[N:]

# Convert future days back to timestamps
future_timestamps = [first_timestamp + (day * 1000 * 60 * 60 * 24) for day in future_days]
future_dates = [datetime.datetime.fromtimestamp(ts // 1000, tz=datetime.timezone.utc).strftime('%Y/%m/%d') 
                for ts in future_timestamps]

# Create smooth curves for plotting
all_timestamps = x_values + future_timestamps
all_extrapolated = list(extrapolated_historical) + list(extrapolated_future)

# ----- Inflection Point Detection -----

# Find local maxima (peaks - high moods)
maxima_indices, maxima_properties = find_peaks(y_values, prominence=0.3)
maxima_timestamps = [x_values[i] for i in maxima_indices]
maxima_values = [y_values[i] for i in maxima_indices]
maxima_labels = [x_labels[i] for i in maxima_indices]

# Find local minima (valleys - low moods)
minima_indices, minima_properties = find_peaks([-y for y in y_values], prominence=0.3)
minima_timestamps = [x_values[i] for i in minima_indices]
minima_values = [y_values[i] for i in minima_indices]
minima_labels = [x_labels[i] for i in minima_indices]

# Combine all inflection points and sort by timestamp
all_inflection_points = []
for ts, val, label, idx in zip(maxima_timestamps, maxima_values, maxima_labels, maxima_indices):
    all_inflection_points.append({'timestamp': ts, 'value': val, 'label': label, 'index': idx, 'type': 'peak'})
for ts, val, label, idx in zip(minima_timestamps, minima_values, minima_labels, minima_indices):
    all_inflection_points.append({'timestamp': ts, 'value': val, 'label': label, 'index': idx, 'type': 'valley'})

all_inflection_points.sort(key=lambda x: x['timestamp'])

# Calculate time differences between consecutive inflection points
time_differences = []
for i in range(len(all_inflection_points) - 1):
    current = all_inflection_points[i]
    next_point = all_inflection_points[i + 1]
    
    time_diff_ms = next_point['timestamp'] - current['timestamp']
    time_diff_days = time_diff_ms / (1000 * 60 * 60 * 24)
    
    # Determine transition type
    if current['type'] == 'valley' and next_point['type'] == 'peak':
        transition_type = 'Low → High'
    elif current['type'] == 'peak' and next_point['type'] == 'valley':
        transition_type = 'High → Low'
    else:
        transition_type = f"{current['type']} → {next_point['type']}"
    
    time_differences.append({
        'from_date': current['label'],
        'to_date': next_point['label'],
        'days': time_diff_days,
        'type': transition_type,
        'from_timestamp': current['timestamp'],
        'to_timestamp': next_point['timestamp']
    })

# ----- Graphing -----

# Create figure with two subplots: main graph and Fourier transform
fig = plt.figure(figsize=(16, 10))

# Main graph (mood over time with extrapolation)
ax1 = plt.subplot(2, 1, 1)
plt.xticks(rotation=45, ha='right')

# Plot the original smooth mood curve
plt.plot(smooth_x_values, smooth_y_values, 'b-', linewidth=2, label='Historical Mood', zorder=1, alpha=0.7)

# Plot the Fourier-reconstructed historical data
plt.plot(x_values, extrapolated_historical, 'g--', linewidth=1.5, label='Fourier Reconstruction', zorder=2, alpha=0.8)

# Plot the extrapolated future data
if len(future_timestamps) > 0:
    plt.plot(future_timestamps, extrapolated_future, 'r--', linewidth=2, label=f'Fourier Extrapolation ({DAYS_TO_EXTRAPOLATE} days)', zorder=2)
    # Add vertical line to separate historical from future
    plt.axvline(x=max(x_values), color='gray', linestyle=':', alpha=0.5, linewidth=1.5)

# Mark maxima (peaks) in green
if maxima_timestamps:
    plt.scatter(maxima_timestamps, maxima_values, color='green', s=100, 
               marker='^', zorder=3, label='High Mood (Peak)', edgecolors='darkgreen', linewidths=1.5)

# Mark minima (valleys) in red
if minima_timestamps:
    plt.scatter(minima_timestamps, minima_values, color='red', s=100, 
               marker='v', zorder=3, label='Low Mood (Valley)', edgecolors='darkred', linewidths=1.5)

# Annotate time differences on the graph
for i, diff in enumerate(time_differences):
    # Calculate midpoint for annotation
    mid_timestamp = (diff['from_timestamp'] + diff['to_timestamp']) / 2
    mid_x = mid_timestamp
    
    # Find corresponding y value from smooth curve
    closest_idx = np.argmin(np.abs(smooth_x_values - mid_x))
    mid_y = smooth_y_values[closest_idx]
    
    # Format the annotation text
    days_text = f"{diff['days']:.1f} days"
    type_text = diff['type']
    annotation_text = f"{type_text}\n{days_text}"
    
    # Add annotation with arrow
    arrow_props = dict(arrowstyle='<->', lw=1.5, color='gray')
    plt.annotate(annotation_text, 
                xy=(mid_x, mid_y),
                xytext=(mid_x, mid_y + 0.5),
                ha='center',
                fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7, edgecolor='gray'),
                arrowprops=arrow_props)

# Combine x-axis ticks for historical and future
tick_interval = max(1, len(x_values) // 10)
selected_x_ticks = x_values[::tick_interval]
selected_x_labels = x_labels[::tick_interval]

if future_timestamps:
    future_tick_interval = max(1, len(future_timestamps) // 5)
    selected_future_ticks = future_timestamps[::future_tick_interval]
    selected_future_labels = future_dates[::future_tick_interval]
    all_x_ticks = list(selected_x_ticks) + list(selected_future_ticks)
    all_x_labels = list(selected_x_labels) + list(selected_future_labels)
else:
    all_x_ticks = selected_x_ticks
    all_x_labels = selected_x_labels

plt.xticks(all_x_ticks, all_x_labels)
plt.yticks(
    [0, 1, 2, 3, 4],
    ['-2 Horrendous', '-1 Very bad', '+0 Not good', '+1 Decent', '+2 Excellent']
)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Mood Rating', fontsize=12)
plt.title('Mood Analysis with Fourier Extrapolation', fontsize=14, fontweight='bold')
plt.legend(loc='upper left', fontsize=10)
plt.grid(True, alpha=0.3, linestyle='--')

# Add info about top frequencies used
if len(top_frequencies) > 0:
    freq_info = f"Top {NUM_TOP_FREQUENCIES} frequencies used for extrapolation"
    plt.text(0.02, 0.98, freq_info, transform=ax1.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

# Fourier Transform Graph (frequency domain)
ax2 = plt.subplot(2, 1, 2)

# Only show positive frequencies (since we're dealing with real signals)
positive_freq_mask = fft_frequencies >= 0
positive_frequencies = fft_frequencies[positive_freq_mask]
positive_magnitudes = fft_magnitude[positive_freq_mask]

# Convert frequencies to cycles per day (period in days)
periods = np.where(positive_frequencies > 0, 1.0 / positive_frequencies, np.inf)

# Plot full frequency spectrum
plt.plot(positive_frequencies[:len(positive_frequencies)//2], 
         positive_magnitudes[:len(positive_frequencies)//2], 
         'b-', linewidth=1.5, alpha=0.6, label='All Frequencies')

# Highlight top frequencies used for extrapolation
top_positive_indices = [idx for idx in top_frequency_indices if idx < len(positive_frequencies)]
if top_positive_indices:
    top_freqs_plot = positive_frequencies[top_positive_indices]
    top_mags_plot = positive_magnitudes[top_positive_indices]
    plt.scatter(top_freqs_plot, top_mags_plot, 
               color='red', s=150, marker='o', zorder=3, 
               label=f'Top {NUM_TOP_FREQUENCIES} Frequencies (Used)', 
               edgecolors='darkred', linewidths=2)
    
    # Annotate top frequencies with their periods
    for freq, mag, idx in zip(top_freqs_plot, top_mags_plot, top_positive_indices):
        period_days = 1.0 / freq if freq > 0 else np.inf
        if period_days < 1000:  # Only annotate if period is reasonable
            plt.annotate(f'{period_days:.1f}d', 
                        xy=(freq, mag),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, ha='left',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

plt.xlabel('Frequency (cycles/day)', fontsize=12)
plt.ylabel('Magnitude', fontsize=12)
plt.title('Fourier Transform - Frequency Domain Analysis', fontsize=14, fontweight='bold')
plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3, linestyle='--')
plt.xscale('log')  # Use log scale for better visualization

plt.subplots_adjust(bottom=0.15, left=0.1, right=0.95, top=0.95, hspace=0.3)

plt.savefig('graph.png', dpi=300, bbox_inches='tight')
plt.show()
