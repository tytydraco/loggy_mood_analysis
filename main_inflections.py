import os
import base64
import gzip
import json
import datetime
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
from scipy.signal import find_peaks
import numpy as np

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

plt.figure(figsize=(14, 8))
plt.xticks(rotation=45, ha='right')

# Plot the main mood curve
plt.plot(smooth_x_values, smooth_y_values, 'b-', linewidth=2, label='Mood Trend', zorder=1)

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

plt.xticks(x_values, x_labels)
plt.yticks(
    [0, 1, 2, 3, 4],
    ['-2 Horrendous', '-1 Very bad', '+0 Not good', '+1 Decent', '+2 Excellent']
)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Mood Rating', fontsize=12)
plt.title('Mood Analysis with Inflection Points and Transition Times', fontsize=14, fontweight='bold')
plt.legend(loc='upper left', fontsize=10)
plt.grid(True, alpha=0.3, linestyle='--')
plt.subplots_adjust(bottom=0.25, left=0.15, right=0.95, top=0.95)

# Add summary statistics as text box
if time_differences:
    low_to_high = [d['days'] for d in time_differences if d['type'] == 'Low → High']
    high_to_low = [d['days'] for d in time_differences if d['type'] == 'High → Low']
    
    stats_text = []
    if low_to_high:
        avg_recovery = np.mean(low_to_high)
        stats_text.append(f"Avg Low→High: {avg_recovery:.1f} days")
    if high_to_low:
        avg_decline = np.mean(high_to_low)
        stats_text.append(f"Avg High→Low: {avg_decline:.1f} days")
    
    if stats_text:
        stats_str = '\n'.join(stats_text)
        plt.text(0.02, 0.98, stats_str, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.savefig('graph.png', dpi=300, bbox_inches='tight')
plt.show()
