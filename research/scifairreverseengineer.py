# -*- coding: utf-8 -*-
"""
RadAI Evaluation — SciFair Reverse Engineer
=============================================
NOTE: This file is a Google Colab notebook exported to Python.
It is designed to run on Google Colab with a GPU and Google Drive mounted.
All file paths reference /content/drive/MyDrive/ which is the standard
Colab + Google Drive path. It will not run locally without modification.

To run: open the original Colab notebook at
    https://colab.research.google.com/drive/1lrmujQJtLpRTCIKAn5xnL7SpVTPn8yK8

This file is included in the repo for reference and reproducibility only.
The video pipeline (pipeline/) does not depend on this file.
"""

# EGD-CXR

## Reading the prediction on Test set ( Intention sequence with more diagnosis )
"""

import json

# Step 1: Open the JSON file
with open('/content/drive/MyDrive/egd_cxr_predictions_test_set.json', 'r') as file:
    # Step 2: Load the JSON content
    data = json.load(file)

# Step 3: Access the data (example usage)
print(data)  # This will print the entire JSON content

# prompt: force remount google drive

from google.colab import drive
drive.mount('/content/drive', force_remount=True)

"""# Reading the ground-truth test set  intention sequence with some diagnosis"""

import json

# Step 1: Open the JSON file
with open('/content/drive/MyDrive/val.json', 'r') as file:
    # Step 2: Load the JSON content
    data_g = json.load(file)

# Step 3: Access the data (example usage)
print(data_g)  # This will print the entire JSON content

data['results']

data_g

"""# Summarizing some of the diagnosis into the intentions using simple search for ground truth"""

def map_sentences_to_labels(data):
    # Define the mapping from keywords to Chexpert labels
    label_mapping = {
        'cardiomegaly': 'Cardiomegaly',
        'edema': 'Edema',
        'pneumonia': 'Pneumonia',
        'atelectasis': 'Atelectasis',
        'effusion': 'Effusion',
        'pneumothorax': 'Pneumothorax',
        'opacit': 'Lung Opacity'
    }

    def find_label(sentence):
        sentence_lower = sentence.lower()
        for keyword, label in label_mapping.items():
            if keyword in sentence_lower:
                return label
        return sentence  # Return original sentence if no label matches

    # Process each entry in the data dictionary
    converted_data = {}
    for key, value in data.items():
        converted_data[key] = {
            'sentences': [find_label(sentence) for sentence in value['sentences']],
            'duration': value.get('duration', None),
            'timestamps': value.get('timestamps', [])
        }

    return converted_data

# Example data (assuming 'data_g' is defined similarly to the original example)


# Convert sentences to Chexpert labels
converted_data_g = map_sentences_to_labels(data_g)

# Print the converted data
for key, value in converted_data_g.items():
    print(f"Key: {key}")
    print("Sentences:", value['sentences'])
    print("Duration:", value['duration'])
    print("Timestamps:", value['timestamps'])
    print()

"""# Summarizing some of the diagnosis into the intentions using simple search for prediction by TGID"""

def map_sentences_to_labels(data):
    # Define the mapping from keywords to Chexpert labels
    label_mapping = {
        'cardiomegaly': 'Cardiomegaly',
        'edema': 'Edema',
        'pneumonia': 'Pneumonia',
        'atelectasis': 'Atelectasis',
        'effusion': 'Effusion',
        'pneumothorax': 'Pneumothorax',
        'opacit': 'Lung Opacity'
    }

    def find_label(sentence):
        sentence_lower = sentence.lower()
        for keyword, label in label_mapping.items():
            if keyword in sentence_lower:
                return label
        return sentence  # Return original sentence if no label matches

    # Process each entry in the data dictionary
    converted_data = {}
    for key, value in data.items():
        converted_data[key] = []
        for item in value:
            labeled_sentence = find_label(item['sentence'])
            converted_data[key].append({
                'sentence': labeled_sentence,
                'timestamp': item['timestamp']
            })

    return converted_data


# Convert sentences to Chexpert labels
converted_data_p = map_sentences_to_labels(data['results'])

# Print the converted data
for key, value in converted_data_p.items():
    print(f"Key: {key}")
    for item in value:
        print("Sentence:", item['sentence'])
        print("Timestamp:", item['timestamp'])
    print()

"""# Calculating the time-overlap score using the preicted and ground-truth intension sequence"""

def find_timestamp_for_abnormality(abnormality, data):
    """
    Find the timestamp for a given abnormality in the data.

    Parameters:
    - abnormality: The abnormality to search for
    - data: List of dictionaries containing sentences and timestamps

    Returns:
    - Timestamp for the abnormality, or None if not found
    """
    for item in data:
        if abnormality.lower() in item['sentence'].lower():
            return item['timestamp']
    return None

def calculate_overlap_score(pred_interval, true_interval):
    """
    Calculate the overlap score between predicted and true intervals based on the given formula.

    Parameters:
    - pred_interval: A tuple or list (start_time, end_time) for the predicted interval
    - true_interval: A tuple or list (start_time, end_time) for the true interval

    Returns:
    - overlap_score: A float between 0 and 1 representing the overlap score
    """
    # Unpack intervals
    pred_start, pred_end = pred_interval
    true_start, true_end = true_interval

    # Find the overlapping region
    overlap_start = max(pred_start, true_start)
    overlap_end = min(pred_end, true_end)

    # Calculate the length of the overlap
    overlap_length = max(0, overlap_end - overlap_start)

    # Calculate the length of the true interval
    true_length = true_end - true_start

    # Avoid division by zero; if true_length is 0, return 0
    if true_length == 0:
        return 0

    # Calculate overlap score based on the given formula
    overlap_score = overlap_length / true_length

    return overlap_score

def calculate_scores_for_all_ids(predicted, true, abnormalities_mapping):
    """
    Calculate the overlap scores for all IDs based on the predicted and true data.

    Parameters:
    - predicted: Dictionary of predicted intervals
    - true: Dictionary of true intervals
    - abnormalities_mapping: Mapping of abnormalities to their true forms

    Returns:
    - scores: Dictionary with overlap scores for each ID and abnormality
    """
    scores = {}

    for id_key in true:  # Iterate through all IDs in the ground truth
        scores[id_key] = {}

        # Extract true sentences and timestamps
        true_sentences = true[id_key]['sentences']
        true_timestamps = true[id_key]['timestamps']

        # Create a list of sentence-timestamp pairs for true data
        true_data = [{'sentence': s, 'timestamp': t} for s, t in zip(true_sentences, true_timestamps)]

        # Iterate through each abnormality in the mapping
        for key, value in abnormalities_mapping.items():
            # Find the true timestamp for the given abnormality
            true_timestamp = find_timestamp_for_abnormality(value, true_data)

            if true_timestamp is not None:
                # Find the corresponding predicted timestamp
                pred_timestamp = find_timestamp_for_abnormality(value, predicted.get(id_key, []))

                if pred_timestamp is None:
                    # Abnormality is present in ground truth but not in predicted data
                    scores[id_key][key] = 0
                else:
                    # Abnormality is present in both predicted and ground truth data
                    scores[id_key][key] = calculate_overlap_score(pred_timestamp, true_timestamp)

    return scores

# Mapping of abnormalities to their predicted and true forms
abnormalities_mapping = {
    'cardiomegaly': 'Cardiomegaly',
    'edema': 'Edema',
    'pneumonia': 'Pneumonia',
    'atelectasis': 'Atelectasis',
    'effusion': 'Effusion',
    'pneumothorax': 'Pneumothorax',
    'lung opacity': 'Lung Opacity'
}

# Calculate scores for all IDs
scores = calculate_scores_for_all_ids(converted_data_p, converted_data_g, abnormalities_mapping)
print(scores)

"""# Plotting the Time-overlap score and calculating confidence band (95% CI)"""

import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Function to prepare the data for plotting
def prepare_data_for_plotting(scores, abnormalities_mapping):
    # Create a DataFrame to store the scores
    data = []
    for id_key, abnormalities in scores.items():
        for abnormality, score in abnormalities.items():
            data.append({
                'Abnormality': abnormality,
                'Score': score
            })

    # Convert to DataFrame
    df = pd.DataFrame(data)
    return df

# Function to compute 95% confidence interval using bootstrapping
def bootstrap_ci(data, func=np.mean, num_samples=1000, ci=95):
    """Calculate the confidence interval using the bootstrapping method."""
    bootstrapped_samples = [func(np.random.choice(data, size=len(data), replace=True)) for _ in range(num_samples)]
    lower_bound = np.percentile(bootstrapped_samples, (100 - ci) / 2)
    upper_bound = np.percentile(bootstrapped_samples, 100 - (100 - ci) / 2)
    return lower_bound, upper_bound

# Function to create a summary table with bootstrap confidence intervals
def create_summary_table(df):
    summary_data = []

    for abnormality in df['Abnormality'].unique():
        scores = df[df['Abnormality'] == abnormality]['Score']
        mean_score = scores.mean()
        median_score = scores.median()
        var_score = scores.var()

        # Bootstrap confidence intervals for mean, median, and variance
        mean_ci_lower, mean_ci_upper = bootstrap_ci(scores, func=np.mean)
        median_ci_lower, median_ci_upper = bootstrap_ci(scores, func=np.median)
        var_ci_lower, var_ci_upper = bootstrap_ci(scores, func=np.var)

        summary_data.append({
            'Abnormality': abnormality,
            'Mean Score': mean_score,
            'Mean CI Lower': mean_ci_lower,
            'Mean CI Upper': mean_ci_upper,
            'Median Score': median_score,
            'Median CI Lower': median_ci_lower,
            'Median CI Upper': median_ci_upper,
            'Variance Score': var_score,
            'Variance CI Lower': var_ci_lower,
            'Variance CI Upper': var_ci_upper
        })

    summary_df = pd.DataFrame(summary_data)
    return summary_df

# Example scores (replace with actual data from calculate_scores_for_all_ids function)
# scores = {...}
# abnormalities_mapping = {...}

# Prepare the data for plotting
df = prepare_data_for_plotting(scores, abnormalities_mapping)

# Create the figure
fig = go.Figure()

# Add traces with specified colors
color_map = {
    'cardiomegaly': 'lightseagreen',
    'edema': 'rgba(134,190,34,0.97)',
    'atelectasis': 'rgba(200,190,100,0.10)',
    'effusion': 'rgba(232,90,200,0.50)',
    'pneumothorax': 'rgba(222,111,11,0.50)',
    'pneumonia': 'lightseagreen',
    'lung opacity': 'rgba(202,101,110,0.50)'
}

# Plot each abnormality in the specified order
for abnormality, color in color_map.items():
    if abnormality in df['Abnormality'].unique():
        fig.add_trace(go.Violin(y=df[df['Abnormality'] == abnormality]['Score'],
                                x=[abnormality] * len(df[df['Abnormality'] == abnormality]['Score']),
                                box_visible=True, line_color='black', meanline_visible=True,
                                fillcolor=color, opacity=0.6, name=abnormality.capitalize()))

# Update layout with category order
fig.update_layout(
    yaxis_title="Overlap Score",
    xaxis_title="Abnormality",
    title="Violin Plot of Overlap Scores for Abnormalities",
    xaxis=dict(categoryorder='array', categoryarray=list(color_map.keys()))  # Ensuring the order matches color_map
)

# Create a summary table
summary_df = create_summary_table(df)

# Create a Plotly table with confidence intervals
table_fig = go.Figure(data=[go.Table(
    header=dict(values=list(summary_df.columns),
                fill_color='paleturquoise',
                align='left'),
    cells=dict(values=[summary_df[col] for col in summary_df.columns],
               fill_color='lavender',
               align='left'))
])

# Show the plots
fig.show()
table_fig.show()

summary_df

"""# IOU CALCULATION COMBINED (EGD-CXR)

Calculating the IoU score for the true and predicted heatmaps for each diagnosis in the output report. Region Extraction ( Module ) extracts the frames and combines them using mean method.
"""

all_scanpaths = {
    'c3a8a376-a4621465-bb65ba5d-d8dd3daa-e3e005eb': np.array([
        [64.0, 64.0, 0.139], [65.17, 66.24, 0.247], [68.54, 76.31, 0.093],
        [67.23, 74.33, 0.233], [65.82, 84.54, 0.217], [46.02, 70.88, 0.342],
        [51.97, 71.93, 0.193], [45.60, 60.65, 0.226], [53.04, 60.07, 0.266],
        [68.81, 45.28, 0.233], [32.27, 71.11, 0.318], [34.74, 78.13, 0.302],
        [56.62, 80.05, 0.098], [56.53, 61.23, 0.163], [63.44, 78.72, 0.139],
        [71.33, 63.03, 0.215], [72.81, 40.44, 0.178], [78.11, 28.53, 0.210],
        [74.26, 36.85, 0.085], [73.52, 72.33, 0.032], [57.16, 103.76, 0.226],
        [60.56, 111.73, 0.028]
    ]),
    '2e91d8f4-8ed7f9cd-05e24f7f-782051c7-41b0859e': np.array([
        [64.0, 64.0, 0.134], [62.0, 70.85, 0.217], [61.39, 46.4, 0.185],
        [63.27, 52.75, 0.289], [60.37, 44.16, 0.349], [55.97, 82.44, 0.211],
        [67.2, 86.13, 0.226], [57.39, 53.43, 0.312], [49.59, 42.99, 0.353],
        [57.31, 46.9, 0.337], [55.53, 47.72, 0.347], [57.32, 48.5, 0.348],
        [50.73, 48.46, 0.344], [49.82, 44.08, 0.370], [54.4, 37.6, 0.349],
        [51.2, 42.64, 0.298], [48.48, 41.76, 0.316], [57.7, 34.93, 0.387],
        [55.95, 50.85, 0.260], [45.62, 36.71, 0.395], [52.94, 35.12, 0.422],
        [67.42, 34.92, 0.342], [70.97, 59.71, 0.257], [67.74, 63.58, 0.172],
        [62.85, 76.15, 0.197], [70.53, 82.64, 0.093], [58.08, 90.33, 0.243],
        [59.2, 93.03, 0.174], [72.24, 52.96, 0.014], [56.61, 78.01, 0.220],
        [53.73, 80.43, 0.135], [47.06, 60.35, 0.203], [49.02, 76.61, 0.214],
        [67.52, 86.54, 0.109], [69.31, 70.68, 0.109], [59.8, 90.34, 0.076],
        [59.8, 90.34, 0.076], [48.59, 68.93, 0.286], [62.55, 72.67, 0.249],
        [71.99, 72.68, 0.159], [86.28, 43.33, 0.214], [85.97, 42.35, 0.229],
        [51.97, 73.24, 0.216], [77.45, 94.63, 0.039], [59.13, 107.19, 0.034],
        [69.77, 103.99, 0.022], [49.77, 91.83, 0.092]
    ]),
    '3886caca-be633d03-fc93f41c-7aea5d72-8097ccbf': np.array([
        [64.0, 64.0, 0.231], [51.15, 69.45, 0.290], [73.14, 79.29, 0.188],
        [57.28, 69.60, 0.331], [57.84, 63.67, 0.402], [78.50, 97.50, 0.193],
        [72.77, 103.07, 0.189], [67.48, 101.83, 0.313], [50.74, 70.32, 0.349],
        [55.41, 67.00, 0.298], [69.31, 74.54, 0.318], [72.70, 39.59, 0.458],
        [63.87, 47.61, 0.405], [68.41, 46.85, 0.382], [67.0, 62.63, 0.328],
        [76.57, 97.35, 0.325], [75.20, 60.40, 0.502], [73.95, 43.07, 0.414],
        [78.18, 44.41, 0.396], [63.19, 51.82, 0.375], [63.19, 51.82, 0.375],
        [63.29, 88.28, 0.329], [64.22, 63.60, 0.310], [65.36, 47.81, 0.372],
        [72.74, 42.57, 0.403], [75.70, 47.15, 0.332], [82.08, 39.29, 0.333],
        [78.0, 47.24, 0.306], [61.10, 39.20, 0.449], [70.92, 36.17, 0.368],
        [63.56, 36.01, 0.362], [69.75, 65.06, 0.277], [58.50, 47.36, 0.414],
        [45.75, 64.90, 0.292], [52.14, 81.20, 0.303], [69.70, 73.47, 0.241],
        [68.39, 76.76, 0.138], [60.96, 81.80, 0.228], [54.78, 38.91, 0.381],
        [62.82, 48.97, 0.368], [64.52, 41.85, 0.346], [65.71, 58.36, 0.383],
        [71.04, 74.17, 0.417]
    ]),
    '038b7f92-c1a46e11-057bf8a5-2b13ce28-b95de6bb': np.array([
        [64.0, 64.0, 0.159], [54.75, 62.44, 0.291], [54.39, 60.07, 0.263],
        [54.04, 65.10, 0.295], [35.93, 67.33, 0.350], [37.81, 63.79, 0.289],
        [37.38, 56.64, 0.332], [67.49, 31.87, 0.340], [75.05, 111.14, 0.171],
        [67.49, 31.87, 0.340], [75.05, 111.14, 0.171], [76.05, 108.36, 0.145],
        [77.57, 17.55, 0.319], [74.79, 19.13, 0.329], [36.02, 37.29, 0.273],
        [45.47, 68.47, 0.158], [46.71, 67.45, 0.117], [30.58, 60.51, 0.283],
        [39.66, 84.34, 0.036], [68.25, 58.81, 0.038], [30.91, 57.18, 0.0]
    ]),
    '80aad8eb-4d7606d7-7d32f321-3388a97f-a3bfd76f': np.array([
        [64.0, 64.0, 0.0], [48.6, 64.67, 0.225], [60.99, 67.01, 0.170],
        [79.31, 73.66, 0.043], [79.38, 83.77, 0.062], [69.14, 75.72, 0.046],
        [67.50, 59.22, 0.236], [65.12, 62.71, 0.249], [54.30, 63.20, 0.297],
        [51.51, 62.93, 0.286], [62.07, 72.90, 0.109], [64.92, 76.03, 0.049],
        [60.65, 64.57, 0.0], [70.03, 61.78, 0.005], [67.73, 84.33, 0.0],
        [80.94, 101.52, 0.097], [75.75, 74.66, 0.105], [75.94, 93.31, 0.196],
        [44.69, 95.93, 0.058], [79.04, 104.73, 0.036], [44.69, 95.93, 0.058],
        [79.04, 104.73, 0.036], [40.27, 96.41, 0.079], [71.96, 100.38, 0.0],
        [37.98, 94.88, 0.035], [99.28, 43.71, 0.0], [65.41, 89.05, 0.006],
        [87.25, 119.81, 0.163], [77.36, 99.99, 0.0], [87.45, 23.67, 0.257],
        [62.37, 30.94, 0.151], [45.19, 45.09, 0.140]
    ]),
    'bbf0b766-1ff7deb3-006c094c-f431c601-328f69b1': np.array([
        [64.0, 64.0, 0.138], [65.33, 68.73, 0.205], [71.54, 71.49, 0.160],
        [62.03, 66.99, 0.159], [58.75, 75.22, 0.192], [51.63, 79.69, 0.275],
        [75.05, 55.01, 0.340], [80.99, 55.96, 0.232], [78.22, 65.66, 0.149],
        [77.53, 57.96, 0.289], [73.18, 60.80, 0.265], [70.55, 64.33, 0.289],
        [82.53, 75.84, 0.236], [79.56, 67.69, 0.214], [67.53, 88.59, 0.123],
        [67.92, 73.11, 0.220], [67.30, 46.94, 0.284], [58.05, 46.24, 0.439],
        [80.18, 82.58, 0.202], [86.51, 93.31, 0.236], [80.18, 82.58, 0.202],
        [86.51, 93.31, 0.236], [87.77, 93.50, 0.181], [87.33, 44.06, 0.282],
        [86.02, 48.83, 0.225], [83.53, 110.32, 0.171], [32.72, 97.89, 0.348],
        [28.67, 77.75, 0.325], [60.34, 81.14, 0.261], [82.35, 45.54, 0.342],
        [54.25, 100.70, 0.233], [83.01, 91.68, 0.040], [87.90, 93.50, 0.078],
        [75.09, 89.79, 0.248], [100.61, 100.69, 0.113], [89.46, 48.55, 0.172],
        [80.43, 44.49, 0.262], [79.40, 36.17, 0.335], [54.71, 97.12, 0.251]
    ]),
    '91a45e29-dec09d3b-67e76f7f-bc7db2da-2a8e4e9f': np.array([
        [64.0, 64.0, 0.0], [47.58, 64.29, 0.277], [62.64, 71.90, 0.203],
        [73.42, 70.99, 0.230], [78.58, 69.84, 0.250], [76.42, 73.14, 0.215],
        [74.05, 66.97, 0.243], [76.83, 75.31, 0.224], [73.49, 91.81, 0.207],
        [57.32, 67.98, 0.272], [57.04, 75.05, 0.165], [75.05, 88.99, 0.109],
        [75.05, 88.99, 0.109], [74.87, 70.67, 0.154], [68.03, 76.94, 0.101],
        [83.40, 105.76, 0.249], [86.40, 56.28, 0.220], [91.31, 26.31, 0.299],
        [89.09, 33.03, 0.251], [72.94, 109.93, 0.209], [72.53, 108.88, 0.352],
        [65.71, 72.36, 0.203], [68.05, 73.16, 0.174], [69.36, 75.30, 0.150],
        [76.38, 62.36, 0.001], [73.16, 58.34, 0.118], [57.64, 88.84, 0.215],
        [59.15, 96.26, 0.127], [73.0, 39.31, 0.224], [57.36, 44.78, 0.169],
        [65.14, 37.91, 0.251], [68.98, 47.95, 0.206], [62.58, 44.53, 0.255],
        [70.72, 39.59, 0.287], [60.12, 57.69, 0.096], [65.99, 49.27, 0.211],
        [58.47, 79.42, 0.0], [73.15, 39.10, 0.234], [87.79, 42.94, 0.214],
        [53.66, 79.47, 0.120], [45.72, 83.71, 0.095], [43.30, 99.82, 0.202],
        [63.81, 87.84, 0.0], [50.60, 81.27, 0.097]
    ]),
    '928427f2-ea258174-1e7a326a-223e2d87-14e3a792': np.array([
        [64.0, 64.0, 0.293], [54.94, 57.62, 0.343], [68.91, 63.61, 0.321],
        [55.18, 68.96, 0.336], [35.61, 100.96, 0.380], [34.72, 110.68, 0.276],
        [47.58, 108.83, 0.335], [44.63, 85.04, 0.404], [38.95, 67.40, 0.480],
        [54.81, 68.37, 0.501], [81.04, 63.78, 0.332], [77.46, 67.15, 0.347],
        [69.56, 78.23, 0.369], [67.63, 67.71, 0.398], [72.11, 54.0, 0.339],
        [84.72, 54.74, 0.322], [88.37, 58.03, 0.342], [58.97, 67.28, 0.396],
        [49.81, 71.96, 0.389], [52.01, 77.48, 0.472], [60.07, 74.18, 0.369],
        [53.44, 61.64, 0.399], [67.35, 72.97, 0.326], [76.84, 41.46, 0.443],
        [61.69, 64.16, 0.436], [73.79, 58.94, 0.397], [50.59, 62.15, 0.328],
        [52.19, 34.76, 0.379], [57.72, 60.39, 0.339], [83.24, 87.82, 0.298],
        [87.26, 84.02, 0.336], [36.06, 93.41, 0.323]
    ]),
    '76b2e6be-81f1258e-48f1530c-6a49fbc3-bf4d1f40': np.array([
        [64.0, 64.0, 0.099], [43.94, 60.49, 0.240], [43.54, 67.12, 0.184],
        [50.47, 76.0, 0.259], [34.60, 74.07, 0.305], [36.66, 71.71, 0.373],
        [39.95, 68.43, 0.351], [31.30, 66.89, 0.357], [16.45, 68.04, 0.304],
        [22.52, 69.93, 0.295], [27.09, 69.19, 0.246], [47.18, 64.48, 0.129],
        [21.99, 66.36, 0.365], [20.59, 63.26, 0.326], [25.40, 93.35, 0.156],
        [46.19, 97.62, 0.004], [54.12, 106.51, 0.0], [23.80, 103.35, 0.107],
        [20.99, 80.30, 0.072], [23.02, 53.79, 0.218], [18.96, 52.68, 0.310],
        [29.55, 70.91, 0.130], [25.99, 57.61, 0.235]
    ]),
    'a5c51c89-89622969-5c075934-3d5ec461-d6e25a19': np.array([
        [64.0, 64.0, 0.258], [66.64, 64.46, 0.249], [77.85, 60.90, 0.160],
        [95.90, 44.63, 0.139], [95.46, 83.97, 0.039], [95.90, 44.63, 0.139],
        [95.46, 83.97, 0.039], [37.53, 75.95, 0.356], [35.53, 71.99, 0.318],
        [86.26, 64.53, 0.212], [83.62, 59.52, 0.205], [76.31, 30.28, 0.215],
        [53.37, 60.33, 0.307], [48.38, 68.61, 0.270], [44.54, 87.92, 0.127],
        [59.37, 80.64, 0.227], [84.24, 76.90, 0.178], [78.47, 78.34, 0.095],
        [91.79, 53.98, 0.049], [87.10, 46.19, 0.089], [41.48, 39.07, 0.259],
        [65.96, 40.68, 0.125]
    ]),
    '02b41933-ca4b4737-a90fecbe-227d7abf-ec5ddcca': np.array([
        [64.0, 64.0, 0.0], [71.88, 56.70, 0.0], [56.71, 36.77, 0.151],
        [63.06, 24.48, 0.122], [82.25, 8.20, 0.244], [75.74, 18.33, 0.158],
        [78.82, 54.46, 0.0], [93.89, 12.93, 0.130], [71.76, 92.60, 0.052],
        [66.94, 39.86, 0.0], [75.30, 65.07, 0.0], [80.01, 18.40, 0.033],
        [67.0, 22.91, 0.268], [51.72, 23.59, 0.257], [51.72, 23.59, 0.257],
        [79.09, 47.11, 0.0], [68.90, 57.53, 0.0], [61.41, 54.70, 0.0],
        [91.14, 108.97, 0.048], [67.91, 65.66, 0.0], [66.06, 71.43, 0.049],
        [56.88, 77.67, 0.131], [64.95, 70.07, 0.064], [59.72, 68.74, 0.134],
        [42.20, 84.98, 0.0], [64.82, 87.59, 0.0], [49.90, 71.70, 0.154],
        [44.07, 70.76, 0.041], [61.97, 73.05, 0.0], [58.53, 112.08, 0.0],
        [48.85, 78.78, 0.048], [46.55, 77.0, 0.097], [79.82, 55.28, 0.0],
        [79.07, 46.50, 0.0], [85.49, 86.80, 0.0], [48.27, 73.03, 0.155],
        [42.47, 62.19, 0.113], [50.12, 55.93, 0.246], [35.45, 53.56, 0.263],
        [33.99, 42.13, 0.250], [27.60, 33.78, 0.309], [40.24, 63.19, 0.101],
        [24.58, 72.64, 0.236]
    ]),
    'a2a98c0f-4e042d9f-630ab121-c6f0c6d7-3fc7e1bf': np.array([
        [64.0, 64.0, 0.057], [55.43, 69.62, 0.219], [49.90, 63.77, 0.230],
        [52.50, 65.44, 0.381], [55.18, 58.19, 0.369], [65.35, 72.70, 0.137],
        [69.33, 70.17, 0.235], [63.65, 72.99, 0.283], [46.77, 68.95, 0.322],
        [55.08, 69.39, 0.309], [58.21, 69.98, 0.357], [63.90, 96.77, 0.277],
        [46.24, 73.85, 0.306], [49.71, 49.98, 0.324], [64.55, 43.70, 0.326],
        [69.69, 93.84, 0.122], [88.41, 88.48, 0.273], [66.13, 24.76, 0.446],
        [47.15, 41.08, 0.438], [45.05, 37.69, 0.424], [51.84, 25.90, 0.426],
        [66.30, 23.38, 0.409], [78.07, 105.52, 0.212], [73.36, 60.03, 0.162],
        [83.93, 83.38, 0.083], [68.18, 113.65, 0.182], [49.41, 32.99, 0.391],
        [49.89, 52.0, 0.305], [51.36, 41.79, 0.310], [46.22, 67.78, 0.253],
        [54.88, 88.90, 0.072], [52.72, 44.58, 0.288], [71.41, 40.36, 0.310],
        [62.16, 52.32, 0.272], [56.68, 75.18, 0.055], [56.68, 75.18, 0.055],
        [56.57, 67.88, 0.013], [50.03, 51.20, 0.208], [66.78, 48.49, 0.205],
        [74.82, 46.68, 0.297]
    ]),
    '82f43a3b-f8b67cde-6ea58061-6f145d11-266b9f40': np.array([
        [64.0, 64.0, 0.0], [79.45, 47.80, 0.017], [59.19, 58.76, 0.178],
        [50.28, 69.73, 0.242], [54.74, 75.25, 0.167], [41.89, 73.58, 0.300],
        [38.71, 66.81, 0.373], [47.62, 72.75, 0.340], [51.97, 81.51, 0.249],
        [55.44, 87.96, 0.187], [48.94, 87.81, 0.191], [67.57, 105.84, 0.0],
        [28.50, 73.19, 0.228], [34.62, 61.99, 0.232], [70.58, 34.94, 0.196],
        [80.77, 20.61, 0.213], [86.45, 17.04, 0.084], [89.61, 124.89, 0.009],
        [22.68, 103.35, 0.047], [15.72, 74.51, 0.207], [17.98, 67.10, 0.328],
        [64.18, 103.09, 0.0], [36.36, 12.25, 0.0], [22.84, 18.01, 0.116],
        [96.39, 114.31, 0.0], [98.94, 121.28, 0.112], [98.94, 121.28, 0.112],
        [105.10, 54.55, 0.0], [103.28, 69.06, 0.0], [91.70, 118.29, 0.0],
        [23.12, 105.61, 0.0]
    ]),
    'f79f46d3-74a520f1-3039fa3d-eef50e3d-a5ad3e59': np.array([
        [64.0, 64.0, 0.154], [67.33, 69.32, 0.235], [73.16, 62.53, 0.237],
        [80.07, 46.82, 0.191], [73.75, 30.98, 0.403], [63.22, 39.91, 0.340]
    ]),
    '527965ac-94636e2f-72b6537a-79c097b5-e702b31d': np.array([
        [64.0, 64.0, 0.198], [46.08, 69.03, 0.264], [49.98, 71.30, 0.257],
        [51.13, 74.94, 0.321], [49.45, 90.70, 0.353], [54.32, 73.62, 0.201],
        [74.15, 73.84, 0.253], [61.39, 66.24, 0.299], [22.27, 80.13, 0.339],
        [40.76, 74.48, 0.295], [46.13, 71.20, 0.283], [39.78, 70.85, 0.302],
        [55.73, 86.43, 0.244], [39.78, 70.85, 0.302], [55.73, 86.43, 0.244],
        [48.93, 68.20, 0.218], [49.48, 78.08, 0.227], [50.60, 68.27, 0.253],
        [45.37, 77.67, 0.242], [49.56, 62.64, 0.250], [41.42, 67.42, 0.318],
        [51.58, 72.09, 0.244], [69.22, 89.88, 0.228], [67.14, 91.99, 0.273],
        [52.20, 84.02, 0.292], [39.34, 76.04, 0.207], [52.09, 56.31, 0.214],
        [36.22, 88.38, 0.277], [67.33, 96.81, 0.216], [67.28, 93.77, 0.138],
        [54.82, 77.32, 0.126], [56.07, 41.58, 0.295], [60.97, 41.43, 0.266],
        [57.76, 61.0, 0.208], [62.15, 60.87, 0.264], [47.77, 80.69, 0.278],
        [62.47, 72.24, 0.124], [65.16, 88.66, 0.0], [71.37, 51.23, 0.114],
        [62.68, 57.99, 0.095], [58.23, 39.65, 0.366], [44.90, 51.05, 0.217],
        [40.20, 42.49, 0.267], [41.91, 79.64, 0.278], [47.42, 62.38, 0.207],
        [56.75, 65.30, 0.154], [60.23, 45.11, 0.184], [77.80, 41.40, 0.235],
        [64.48, 66.13, 0.144], [45.75, 75.72, 0.227], [42.45, 57.21, 0.109],
        [33.96, 63.26, 0.246]
    ])
}

import os
import pandas as pd
import numpy as np
import json
import cv2

with open('/content/drive/MyDrive/egd_cxr_predictions_test_set.json', 'r') as f:
    predictions_json = json.load(f)


# Build gaze_df from radai scanpaths, rescaled to match report timestamps
_rows = []
for _dicom_id, _scanpath in all_scanpaths.items():
    if _dicom_id not in data['results']:
        continue
    _T = _scanpath[:, 2]
    _X = _scanpath[:, 1]
    _Y = _scanpath[:, 0]
    _D = max(entry['timestamp'][1] for entry in data['results'][_dicom_id])
    _raw_cumsum = np.cumsum(_T)
    if _raw_cumsum[-1] > 0:
        _time_in_secs = _raw_cumsum * (_D / _raw_cumsum[-1])
    else:
        _time_in_secs = np.linspace(0, _D, len(_T))
    for _i in range(len(_T)):
        _rows.append({
            'DICOM_ID': _dicom_id,
            'Time (in secs)': round(_time_in_secs[_i], 6),
            'X': _X[_i],
            'Y': _Y[_i],
        })
gaze_df_rescaled = pd.DataFrame(_rows)
print(f'Built rescaled gaze_df: {len(gaze_df_rescaled)} rows, {gaze_df_rescaled["DICOM_ID"].nunique()} DICOMs')

##########################################################################

def closest(lst, K):
    """Find the closest value to K in lst."""
    return lst[min(range(len(lst)), key=lambda i: abs(lst[i] - K))]

def process_abnormalityp(data, key):
    """Extract timestamps and DICOM IDs for a given abnormality."""
    result = []
    for e in data.items():
        for n in data[e[0]]:
            if n['sentence'] == key:
                result.append((n['timestamp'], e[0]))
                break
    return result

def process_abnormality(data, key):
    """Extract timestamps and DICOM IDs for a given abnormality."""
    result = []
    for e in data:
        for n in range(len(data[e]['sentences'])):
            if  key in data[e]['sentences'][n]:
                result.append((data[e]['timestamps'][n], e))
                break
    return result

def get_patient_id(dicom_id, metadata_csv_path):
    """Get patient ID from DICOM ID."""
    df = pd.read_csv(metadata_csv_path)
    dicom_to_patient_map = dict(zip(df['dicom_id'], df['id']))
    if dicom_id in dicom_to_patient_map:
        return dicom_to_patient_map[dicom_id]
    else:
        raise ValueError(f'DICOM ID {dicom_id} not found in the CSV file.')

def calculate_mean_heatmaps(indices_list, heatmap_path_template):
    """Calculate mean heatmaps for given indices."""
    mean_heatmaps = []
    for i in indices_list:
        if i[0] == i[1]:
            print("wrong cases")
            end_frame = i[1] + 1
        else:
            end_frame = i[1]

        mean = []
        for k in range(i[0], end_frame):
            try:
                hr = cv2.imread(heatmap_path_template.format(i[2], k))
                hr = cv2.resize(hr, dsize=(224, 224), interpolation=cv2.INTER_CUBIC)
                mean.append(hr)
            except Exception as e:
                print(f"Error reading frame {k} for DICOM ID {i[2]}: {e}")
                continue
        if mean:
            mean_heatmaps.append(np.mean(mean, axis=0))
    return mean_heatmaps


def compute_iou_scores(meanp, meanr):
    """Compute Intersection over Union (IoU) scores."""
    scores = []
    for l in range(len(meanr)):
        if l < len(meanp):
            prediction = np.where(meanp[l] <= 84, 0, 255)
        else:
            # No predicted heatmap for this ground truth, assign IoU score of 0
            prediction = np.zeros_like(meanr[l])

        gt = np.where(meanr[l] <= 84, 0, 255)

        intersection = np.logical_and(gt, prediction)
        union = np.logical_or(gt, prediction)

        union_sum = np.sum(union)
        if union_sum == 0:
            iou_score = 0.0
        else:
            iou_score = np.sum(intersection) / union_sum

        scores.append(iou_score)
    return np.array(scores)

def main():
    # Define the list of abnormalities
    abnormalities = [
        'Cardiomegaly', 'Edema', 'Pneumonia', 'Atelectasis', 'Effusion',
        'Pneumothorax', 'Lung Opacity'
    ]

    # Initialize paths
    gaze_data_file_path = '/content/drive/MyDrive/fixations1.csv'
    heatmap_path_template = '/content/drive/MyDrive/heatmap_frames_gaussian/{}/{}_frame.png'

    # Prepare results storage
    all_scores = {}

    for abnormality in abnormalities:
        # Initialize lists
        efft = []
        effp = []

        # Process converted_data_g
        for i in converted_data_g.items():
            for j in range(len(i[1]['sentences'])):
                if  abnormality in i[1]['sentences'][j]:
                    efft.append(i[0])
                    print(f'{abnormality}: found in converted_data_g')
                    break

        # Process converted_data_p
        for i in converted_data_p.items():
            for j in i[1]:
                for k, k1 in j.items():
                    if abnormality in k1:
                        effp.append(i[0])
                        print(f'{abnormality}: found in converted_data_p')
                        break

        # Find the intersection between effp and efft
        reg = list(set(effp).intersection(efft))

        # Process data for the current abnormality
        # Process converted_data_p
        a = process_abnormalityp(converted_data_p, abnormality)
        sp = []
        for w in a:
            st, en = w[0]
            dicom_id = w[1]
            #gaze_df = pd.read_csv(gaze_data_file_path)
            #df1 = gaze_df[gaze_df['DICOM_ID'] == dicom_id].reset_index()
            df1 = gaze_df_rescaled[gaze_df_rescaled['DICOM_ID'] == dicom_id].reset_index()
            x = list(df1['Time (in secs)'].values)
            if not x:          # <-- add this
                continue
            si = x.index(closest(x, st))
            ei = x.index(closest(x, en))
            sp.append((si, ei, dicom_id))

        # Process converted_data_g
        a = process_abnormality(converted_data_g, abnormality)
        sr = []
        for w in a:
            st, en = w[0]
            dicom_id = w[1]
            #gaze_df = pd.read_csv(gaze_data_file_path)
            #df2 = gaze_df[gaze_df['DICOM_ID'] == dicom_id].reset_index()
            df2 = gaze_df_rescaled[gaze_df_rescaled['DICOM_ID'] == dicom_id].reset_index()
            x = list(df2['Time (in secs)'].values)
            if not x:          # <-- add this
                continue
            si = x.index(closest(x, st))
            ei = x.index(closest(x, en))
            sr.append((si, ei, dicom_id))
        print(len(sr), len(sp))
        meanr = calculate_mean_heatmaps(sr, heatmap_path_template)
        meanp = calculate_mean_heatmaps(sp, heatmap_path_template)
        print(len(meanr), len(meanp))

        # Ensure correspondence between meanr and meanp
        scores = compute_iou_scores(meanp, meanr)
        all_scores[abnormality] = scores

        print(f"{abnormality} IoU Scores:", scores)
    return all_scores

if __name__ == "__main__":
    all_scores = main()

sub = gaze_df_rescaled[gaze_df_rescaled['DICOM_ID'] == '928427f2-ea258174-1e7a326a-223e2d87-14e3a792']
print(f'928427f2: {len(sub)} fixations, max time {sub["Time (in secs)"].max():.3f}s')

import plotly.graph_objects as go
import pandas as pd
import numpy as np
import plotly.subplots as sp

# Example data
# Replace `all_scores` with your actual data structure


# Function to compute 95% confidence interval using bootstrapping
def bootstrap_ci(data, func=np.mean, num_samples=1000, ci=95):
    """Calculate the confidence interval using the bootstrapping method."""
    bootstrapped_samples = [func(np.random.choice(data, size=len(data), replace=True)) for _ in range(num_samples)]
    lower_bound = np.percentile(bootstrapped_samples, (100 - ci) / 2)
    upper_bound = np.percentile(bootstrapped_samples, 100 - (100 - ci) / 2)
    return lower_bound, upper_bound

# Create a DataFrame for each abnormality
data = {abnormality: np.array(scores) for abnormality, scores in all_scores.items()}

# Calculate mean, median, and confidence intervals
summary_stats = {
    'Abnormality': [],
    'Mean': [],
    'Mean CI Lower': [],
    'Mean CI Upper': [],
    'Median': [],
    'Median CI Lower': [],
    'Median CI Upper': [],
    'Variance': [],
    'Variance CI Lower': [],
    'Variance CI Upper': []
}

for key, values in data.items():
    if values.size > 0:  # Check if the array is not empty
        mean_val = np.mean(values)
        median_val = np.median(values)
        var_val = np.var(values)

        # Calculate confidence intervals using bootstrapping
        mean_ci_lower, mean_ci_upper = bootstrap_ci(values, func=np.mean)
        median_ci_lower, median_ci_upper = bootstrap_ci(values, func=np.median)
        var_ci_lower, var_ci_upper = bootstrap_ci(values, func=np.var)

        # Append the statistics and confidence intervals
        summary_stats['Abnormality'].append(key)
        summary_stats['Mean'].append(mean_val)
        summary_stats['Mean CI Lower'].append(mean_ci_lower)
        summary_stats['Mean CI Upper'].append(mean_ci_upper)
        summary_stats['Median'].append(median_val)
        summary_stats['Median CI Lower'].append(median_ci_lower)
        summary_stats['Median CI Upper'].append(median_ci_upper)
        summary_stats['Variance'].append(var_val)
        summary_stats['Variance CI Lower'].append(var_ci_lower)
        summary_stats['Variance CI Upper'].append(var_ci_upper)
    else:
        # Handle the case where there are no scores
        summary_stats['Abnormality'].append(key)
        summary_stats['Mean'].append(np.nan)
        summary_stats['Mean CI Lower'].append(np.nan)
        summary_stats['Mean CI Upper'].append(np.nan)
        summary_stats['Median'].append(np.nan)
        summary_stats['Median CI Lower'].append(np.nan)
        summary_stats['Median CI Upper'].append(np.nan)
        summary_stats['Variance'].append(np.nan)
        summary_stats['Variance CI Lower'].append(np.nan)
        summary_stats['Variance CI Upper'].append(np.nan)

# Create a DataFrame for the summary table
summary_df = pd.DataFrame(summary_stats)

# Define a color palette
color_palette = {
    'Cardiomegaly': 'lightblue',
    'Edema': 'lightgreen',
    'Atelectasis': 'lightcoral',
    'Effusion': 'lightpink',
    'Pneumothorax': 'lightgoldenrodyellow',
    'Pneumonia': 'lightsteelblue',
    'Lung Opacity': 'lightgray'
}

# Create the violin plots
violin_fig = go.Figure()

for key, values in data.items():
    violin_fig.add_trace(go.Violin(
        y=values,
        box_visible=True,
        line_color='black',
        meanline_visible=True,
        fillcolor=color_palette.get(key, 'rgba(0,0,0,0.2)'),  # Fallback color
        opacity=0.6,
        name=key
    ))

# Create the summary table
table_fig = go.Figure(data=[go.Table(
    header=dict(values=list(summary_df.columns),
                fill_color='paleturquoise',
                align='left'),
    cells=dict(values=[summary_df[col] for col in summary_df.columns],
               fill_color='lavender',
               align='left'))
])

# Create a subplot figure
fig = sp.make_subplots(rows=1, cols=2, column_widths=[0.7, 0.3],
                       subplot_titles=("Violin Plots", "Summary Table"),
                       specs=[[{"type": "xy"}, {"type": "table"}]])

# Add violin plots to the subplot
for trace in violin_fig.data:
    fig.add_trace(trace, row=1, col=1)

# Add the summary table to the subplot
for trace in table_fig.data:
    fig.add_trace(trace, row=1, col=2)

# Update layout
fig.update_layout(title_text="Violin Plots and Summary Statistics of IoU Scores")
fig.update_xaxes(title_text="Abnormality", row=1, col=1)
fig.update_yaxes(title_text="IoU Score", row=1, col=1)

# Show the plot
fig.show()

"""# Table for the IoU scores for the EGD-CXR"""

summary_df

# Create a DataFrame from the all_scores dictionary
data_df = pd.DataFrame({k: pd.Series(v) for k, v in all_scores.items()})

# Define a color palette
color_palette = {
    'Cardiomegaly': 'lightseagreen',
    'Edema': 'rgba(134,190,34,97)',
    'Atelectasis': 'rgba(200,190,100,10)',
    'Effusion': 'rgba(232,90,200,50)',
    'Pneumothorax': 'rgba(222,111,11,50)',
    'Pneumonia': 'lightseagreen',
    'Lung Opacity': 'rgba(202,101,110,100)'
}

# Initialize the figure
fig = go.Figure()

# Add violin plots dynamically
for abnormality, color in color_palette.items():
    if abnormality in data_df.columns:
        fig.add_trace(go.Violin(
            y=data_df[abnormality],
            box_visible=True,
            line_color='black',
            meanline_visible=True,
            fillcolor=color,
            opacity=0.6,
            name=abnormality
        ))

# Update the layout of the figure
fig.update_layout(
    title="Violin Plots of Abnormalities",
    yaxis_title="IoU Score",
    xaxis_title="Intention (Abnormality)",
    violinmode='overlay'
)

# Show the figure
fig.show()

"""# further plotting  ( Region Extraction + visualization of heatmaps )"""

#Reading the real Actuak report before the summarization

import pickle
# laod a pickle file
with open("/content/Real_report_used_to_create_error_data.pkl", "rb") as file:
    loaded_dictm = pickle.load(file)

# display the dictionary
print(loaded_dictm)

# Prediction by the model ( Intentions or abnormalities with additional diagnosis )
dicom_id='928427f2-ea258174-1e7a326a-223e2d87-14e3a792'
converted_data_p[dicom_id]

dicom_id = '928427f2-ea258174-1e7a326a-223e2d87-14e3a792'
sub = gaze_df_rescaled[gaze_df_rescaled['DICOM_ID'] == dicom_id].reset_index()
times = list(sub['Time (in secs)'].values)

# "Lungs are clear" timestamps
st, en = 12.454127676767678, 14.420568888888889

def closest(lst, K):
    return lst[min(range(len(lst)), key=lambda i: abs(lst[i] - K))]

si = times.index(closest(times, st))
ei = times.index(closest(times, en))
print(f'"Lungs are clear" maps to fixation indices {si} to {ei}')
print(f'That\'s {ei - si + 1} frames out of {len(times)} total')

gaze_df = pd.read_csv('/content/drive/MyDrive/fixations.csv')
print('Total rows:', len(gaze_df))
print('Unique DICOMs:', gaze_df['DICOM_ID'].nunique())
print('Columns:', list(gaze_df.columns))
sub = gaze_df[gaze_df['DICOM_ID'] == '928427f2-ea258174-1e7a326a-223e2d87-14e3a792']
print(f'928427f2: {len(sub)} rows, max time {sub["Time (in secs)"].max()}')

converted_data_p

loaded_dictm[dicom_id]

import os
import cv2
import numpy as np

output_dir = '/content/drive/MyDrive/sentence_heatmaps'
os.makedirs(output_dir, exist_ok=True)

heatmap_path_template = '/content/drive/MyDrive/heatmap_frames_gaussian/{}/{}_frame.png'

def closest(lst, K):
    return lst[min(range(len(lst)), key=lambda i: abs(lst[i] - K))]

saved_count = 0
skipped_count = 0

for dicom_id, sentences in converted_data_p.items():
    if dicom_id not in gaze_df_rescaled['DICOM_ID'].values:
        skipped_count += 1
        continue

    sub = gaze_df_rescaled[gaze_df_rescaled['DICOM_ID'] == dicom_id].reset_index()
    times = list(sub['Time (in secs)'].values)
    if not times:
        continue

    dicom_out = os.path.join(output_dir, dicom_id)
    os.makedirs(dicom_out, exist_ok=True)

    for idx, entry in enumerate(sentences):
        st, en = entry['timestamp']
        sentence = entry['sentence']

        si = times.index(closest(times, st))
        ei = times.index(closest(times, en))
        end_frame = ei + 1 if si == ei else ei + 1  # inclusive

        frames = []
        for k in range(si, end_frame):
            frame_path = heatmap_path_template.format(dicom_id, k)
            if not os.path.exists(frame_path):
                continue
            hr = cv2.imread(frame_path)
            if hr is None:
                continue
            hr = cv2.resize(hr, dsize=(224, 224), interpolation=cv2.INTER_CUBIC)
            frames.append(hr)

        if frames:
            mean_img = np.mean(frames, axis=0).astype(np.uint8)
            safe_sentence = sentence[:60].replace('/', '_').replace(' ', '_').replace('.', '').replace(',', '')
            out_path = os.path.join(dicom_out, f'{idx:02d}_{safe_sentence}.png')
            cv2.imwrite(out_path, mean_img)
            saved_count += 1

print(f'Saved {saved_count} mean heatmaps to {output_dir}')
print(f'Skipped {skipped_count} DICOMs (not in radai scanpaths)')

!zip -r heatmapsentences.zip /content/drive/MyDrive/sentence_heatmaps/

"""# Region Extraction module to extrcat the mean frame for each intention or diagnosis"""

gaze_data_file_path = '/content/drive/MyDrive/fixations1.csv'
heatmap_path_template = '/content/drive/MyDrive/heatmap_frames/{}/{}_frame.png'


a = [converted_data_p[dicom_id][5]['timestamp']+ [dicom_id]]
import pandas as pd
import os
def closest(lst, K):
    return lst[min(range(len(lst)), key=lambda i: abs(lst[i] - K))]


sp_indices = []
for w in a:
    print(w)
    st, en = w[0],w[1]
    dicom_id = w[2]




    if os.path.exists(gaze_data_file_path):
        gaze_df = pd.read_csv(gaze_data_file_path)
        df1 = gaze_df[gaze_df['DICOM_ID'] == dicom_id].reset_index()
        x = list(df1['Time (in secs)'].values)
        si = x.index(closest(x, st))
        ei = x.index(closest(x, en))
        sp_indices.append((si, ei, dicom_id))
    else:
        raise FileNotFoundError(f'Gaze data file not found: {gaze_data_file_path}')



meanp = calculate_mean_heatmaps(sp_indices, heatmap_path_template)

dicom_ids = [i[2] for i in sp_indices]  # Use DICOM IDs from `sr_indices` for plotting




cxr_image_path = f'/home/cougarnet.uh.edu/aawasth3/Eye_Gaze_Research_Data_Set/images/jpg/{dicom_id}.jpg'
cxr_image = cv2.imread(cxr_image_path)

if cxr_image is not None:
        cxr_image = cv2.resize(cxr_image, dsize=(224, 224), interpolation=cv2.INTER_CUBIC)
        #he=cv2.resize(meanp[0], dsize=(224, 224), interpolation=cv2.INTER_CUBIC)
        print(cxr_image.shape,meanp[0].astype(np.int).shape)
        overlay_image =  cv2.addWeighted(cxr_image, 0.6, meanp[0].astype(cxr_image.dtype), 0.6, 0)

plt.imshow(overlay_image)

"""# Some further plotting for the paper like plotting the Eye gaze fixations points on the real image and heatmaps"""

import matplotlib.pyplot as plt
import cv2  # OpenCV for image handling
import pandas as pd
import matplotlib.pyplot as plt
import cv2  # OpenCV for image handling
import pandas as pd
from PIL import Image
# Load the CXR image
cxr_image_path = cxr_image_path = f'/home/cougarnet.uh.edu/aawasth3/Eye_Gaze_Research_Data_Set/images/jpg/{dicom_id}.jpg'  # Replace with your image path
cxr_image = cv2.imread(cxr_image_path)
cxr_images=cv2.resize(cxr_image,(512,512))# Load in grayscale
plt.imshow(cxr_images)

import matplotlib.pyplot as plt
import cv2  # OpenCV for image handling
import pandas as pd
import matplotlib.pyplot as plt
import cv2  # OpenCV for image handling
import pandas as pd
from PIL import Image
# Load the CXR image
cxr_image_path = cxr_image_path = f'/home/cougarnet.uh.edu/aawasth3/Eye_Gaze_Research_Data_Set/images/jpg/{dicom_id}.jpg'  # Replace with your image path
cxr_image = cv2.imread(cxr_image_path, cv2.IMREAD_GRAYSCALE)  # Load in grayscale

# Example gaze_df DataFrame (replace this with your actual DataFrame)
data = {'x': list(gaze_df['x_position'].values), 'y': list(gaze_df['y_position'].values)}  # Replace with actual gaze data
gaze_dfe = pd.DataFrame(data)

# Plotting the CXR image
plt.figure(figsize=(8, 8))
plt.imshow(cxr_image, cmap='gray')

# Overlay eye gaze points from gaze_df
plt.scatter(gaze_dfe['x'], gaze_dfe['y'], color='red', s=200,alpha=0.3)  # s is the marker size

plt.title('Eye Gaze Points Overlayed on CXR Image with Transparency')
plt.axis('off')  # Hide axes for better visualization

# Save the plot to a file
plot_path = 'temp_plot.png'
plt.savefig(plot_path, bbox_inches='tight', pad_inches=0, dpi=300)
plt.close()  # Close the plot to free up memory

# Open the saved plot using PIL and resize it
image = Image.open(plot_path)
resized_image = image.resize((512, 512), Image.ANTIALIAS)

# Save the resized image
resized_image_path = 'resized_gaze_overlay.png'
resized_image.save(resized_image_path)
# Plot the resized image
plt.figure(figsize=(8, 8))
plt.imshow(resized_image)
plt.title('Resized Image with Eye Gaze Points')
plt.axis('off')  # Hide axes for better visualization
plt.show()
print(f'Resized image saved to {resized_image_path}')

import matplotlib.pyplot as plt
import cv2  # OpenCV for image handling
import pandas as pd
from PIL import Image

# Load the CXR image
#dicom_id = 'your_dicom_id_here'  # Replace with your actual DICOM ID
cxr_image_path = f'/home/cougarnet.uh.edu/aawasth3/Eye_Gaze_Research_Data_Set/images/jpg/{dicom_id}.jpg'
cxr_image = cv2.imread(cxr_image_path, cv2.IMREAD_GRAYSCALE)  # Load in grayscale

# Get image dimensions
image_height, image_width = cxr_image.shape

# Example gaze_df DataFrame (replace this with your actual DataFrame)
data = {'x': list(gaze_df['x_position'].values), 'y': list(gaze_df['y_position'].values)}  # Replace with actual gaze data
gaze_dfe = pd.DataFrame(data)

# Filter out points outside the image boundaries
gaze_dfe = gaze_dfe[(gaze_dfe['x'] >= 0) & (gaze_dfe['x'] < image_width) &
                    (gaze_dfe['y'] >= 0) & (gaze_dfe['y'] < image_height)]

# Plotting the CXR image
plt.figure(figsize=(8, 8))
plt.imshow(cxr_image, cmap='gray')

# Spectral encoding for eye gaze points
cmap = plt.cm.get_cmap('Spectral')
for idx, (x, y) in enumerate(zip(gaze_dfe['x'], gaze_dfe['y'])):
    color = cmap(idx / len(gaze_dfe))
    plt.plot(x, y, 'o', markersize=12, color=color, alpha=0.3)
    plt.text(x, y, str(idx + 1), color='white', fontsize=12, ha='center', va='center')
    if idx > 0:
        prev_x, prev_y = gaze_dfe.iloc[idx - 1]['x'], gaze_dfe.iloc[idx - 1]['y']
        plt.plot([prev_x, x], [prev_y, y], '-', color=color, linewidth=1.5)

plt.title('Eye Gaze Points Overlayed on CXR Image with Spectral Encoding')
plt.axis('off')  # Hide axes for better visualization
plt.show()

# Close the plot to free up memory
plt.close()



import matplotlib.pyplot as plt
import cv2
import numpy as np
import os

# Directory paths
heatmap_dir='dicome
# Function to overlay heatmap on CXR image
def overlay_heatmap(cxr_image, heatmap, alpha=0.2):
    # Resize heatmap to match the size of CXR image
    heatmap_resized = cv2.resize(heatmap, (cxr_image.shape[1], cxr_image.shape[0]))


    # Blend heatmap with CXR image
    blended = cv2.addWeighted(cxr_image, 1 - alpha, heatmap_resized, alpha, 0)
    return blended

# Load the CXR image
cxr_image = cv2.imread(cxr_image_path)  # Load in grayscale

# List of heatmap files
heatmap_files = [f for f in os.listdir(heatmap_dir) if f.endswith('.png')]

# Check if there are heatmaps to process
if not heatmap_files:
    print("No heatmap files found in the directory.")
else:
    # Set up the plot grid
    num_rows = (len(heatmap_files) // 4) + (len(heatmap_files) % 4 > 0)
    fig, axes = plt.subplots(nrows=num_rows, ncols=4, figsize=(16, 4 * num_rows))

    for i, heatmap_file in enumerate(heatmap_files):
        # Load the heatmap
        heatmap_path = os.path.join(heatmap_dir, heatmap_file)
        heatmap = cv2.imread(heatmap_path)  # Load heatmap in grayscale

        # Overlay heatmap on CXR image
        blended_image = overlay_heatmap(cxr_image, heatmap)

        # Resize the blended image to 512x512
        resized_image = cv2.resize(blended_image, (512, 512))

        # Plot the image
        ax = axes[i // 4, i % 4]
        ax.imshow(cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Heatmap {i+1}')
        ax.axis('off')

    # Hide any unused subplots
    for j in range(len(heatmap_files), num_rows * 4):
        axes.flat[j].axis('off')

    plt.tight_layout()
    plt.show()