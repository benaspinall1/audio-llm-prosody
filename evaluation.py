import json
import random
import numpy as np
from pathlib import Path
from dialogue_data.adapters.hcrc import HCRCAdapter
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Reading the predictions

# Reading the predictions
predictions = []

prediction_file = Path("results/initial_zero_shot/predictions.jsonl")

if not prediction_file.exists():
    prediction_file = Path("member2_predictions.jsonl")

with open(prediction_file, "r") as file:
    for line in file:
        if line.strip():
            predictions.append(json.loads(line))


# Checking how many predictions we have loaded
print("Total predictions loaded:", len(predictions))

# Displaying the first prediction
print("First prediction:", predictions[0])


# Finding the correct label for the first prediction
sample_id = predictions[0]["sample_id"]

conversation_id = sample_id.split(":")[1]
move_id = sample_id.split(":")[2]

# Loading the conversation from the dataset
adapter = HCRCAdapter()
conversation = adapter.load_conversation(conversation_id)

# Finding the matching utterance
for utterance in conversation.utterances:
    if utterance.id == move_id:
        print("Correct label:", utterance.label)
        print("Predicted label:", predictions[0]["predicted_label"])
        break


# Getting the conversation IDs from all predictions
conversation_ids = set()

for prediction in predictions:
    conversation_id = prediction["sample_id"].split(":")[1]
    conversation_ids.add(conversation_id)

# Storing the correct labels and utterance information
true_labels = {}
utterance_info = {}

for conversation_id in conversation_ids:
    conversation = adapter.load_conversation(conversation_id)

    for utterance in conversation.utterances:
        true_labels[utterance.id] = utterance.label

        duration = None
        if utterance.start is not None and utterance.end is not None:
            duration = utterance.end - utterance.start

        utterance_info[utterance.id] = {
            "word": utterance.text,
            "duration": duration
        }

# Checking the word and the duration for the first prediction
first_move = predictions[0]["sample_id"].split(":")[2]

print("First sample information:", utterance_info[first_move])        

# Checking how many predictions have a matching correct label
matched = 0

for prediction in predictions:
    move_id = prediction["sample_id"].split(":")[2]

    if move_id in true_labels:
        matched = matched + 1

print("Predictions matched:", matched)
print("Predictions missing labels:", len(predictions) - matched)

# Calculating the accuracy for each condition
conditions = ["text_only", "text_context", "audio_only", "audio_context"]

for condition in conditions:
    total = 0
    correct = 0

    for prediction in predictions:
        if prediction["condition"] == condition:
            total = total + 1

            move_id = prediction["sample_id"].split(":")[2]
            true_label = true_labels[move_id]

            if prediction["status"] == "ok" and prediction["predicted_label"] == true_label:
                correct = correct + 1

    accuracy = (correct / total) * 100

    print(condition, "- Accuracy:", round(accuracy, 2), "%")


# Calculating precision, recall, and F1 scores for every condition
# Get the labels that actually appear in the predictions dataset
label_names = set()

for prediction in predictions:
    move_id = prediction["sample_id"].split(":")[2]
    label_names.add(true_labels[move_id])

label_names = sorted(label_names)

for condition in conditions:
    actual_labels = []
    predicted_labels = []

    for prediction in predictions:
        if prediction["condition"] == condition:
            move_id = prediction["sample_id"].split(":")[2]

            actual_labels.append(true_labels[move_id])

            if prediction["status"] == "ok":
                predicted_labels.append(prediction["predicted_label"])
            else:
                predicted_labels.append("failed_prediction")

    # Displaying the classification results
    print("\nResults for:", condition)
    print(classification_report(
        actual_labels,
        predicted_labels,
        labels=label_names,
        zero_division=0
    ))

    # Creating a confusion matrix for every condition
    matrix_labels = sorted(set(actual_labels + predicted_labels))

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=matrix_labels
    )

    print("Confusion matrix for:", condition)
    print("Labels:", matrix_labels)
    print(matrix)
    print("Total predictions in the matrix:", matrix.sum())


    # Saving the matrix as an image
    fig, ax = plt.subplots(figsize=(13, 10))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=matrix_labels
    )

    display.plot(ax=ax, cmap="Blues", xticks_rotation=90)

    plt.title("Confusion Matrix - " + condition)
    plt.tight_layout()
    plt.savefig("results/confusion_matrix_" + condition + ".png")
    plt.close()

    print("Confusion matrix image saved for:", condition)


# Calculating the accuracy for each spoken word in every condition
for condition in conditions:
    word_counts = {}
    word_correct = {}

    for prediction in predictions:
        if prediction["condition"] == condition:
            move_id = prediction["sample_id"].split(":")[2]
            word = utterance_info[move_id]["word"].strip().lower()

            if word not in word_counts:
                word_counts[word] = 0
                word_correct[word] = 0

            word_counts[word] = word_counts[word] + 1

            if prediction["status"] == "ok" and prediction["predicted_label"] == true_labels[move_id]:
                word_correct[word] = word_correct[word] + 1

    # Displaying the accuracy for each word
    print("\nAccuracy by word for:", condition)

    for word in sorted(word_counts):
        accuracy = (word_correct[word] / word_counts[word]) * 100
        print(word, "- Accuracy:", round(accuracy, 2), "%", "- Samples:", word_counts[word])


# Calculating the accuracy based on clip duration
for condition in conditions:
    duration_counts = {"Short": 0, "Medium": 0, "Long": 0}
    duration_correct = {"Short": 0, "Medium": 0, "Long": 0}

    for prediction in predictions:
        if prediction["condition"] == condition:
            move_id = prediction["sample_id"].split(":")[2]
            duration = utterance_info[move_id]["duration"]

            # Skip clips with missing or invalid durations
            if duration is None or duration < 0:
                continue

            if duration < 0.5:
                group = "Short"
            elif duration < 1:
                group = "Medium"
            else:
                group = "Long"

            duration_counts[group] = duration_counts[group] + 1

            if prediction["status"] == "ok" and prediction["predicted_label"] == true_labels[move_id]:
                duration_correct[group] = duration_correct[group] + 1

    # Displaying the accuracy for each duration group
    print("\nAccuracy by duration for:", condition)

    for group in duration_counts:
        total = duration_counts[group]

        if total > 0:
            accuracy = (duration_correct[group] / total) * 100
            print(group, "- Accuracy:", round(accuracy, 2), "%", "- Samples:", total)


# Organizing the predictions to compare the results
samples = {}

for prediction in predictions:
    sample_id = prediction["sample_id"]

    if sample_id not in samples:
        samples[sample_id] = {}

    samples[sample_id][prediction["condition"]] = prediction

# Checking how many samples have all four of the conditions
complete = 0

for sample_id in samples:
    if len(samples[sample_id]) == len(conditions):
        complete = complete + 1

print("\nTotal unique samples:", len(samples))
print("Samples with all four conditions:", complete)

def compare_conditions(first_condition, second_condition, title, first_name, second_name):
    both_correct = 0
    first_only = 0
    second_only = 0
    both_wrong = 0

    for sample_id in samples:
        move_id = sample_id.split(":")[2]
        correct_label = true_labels[move_id]

        first_prediction = samples[sample_id][first_condition]
        second_prediction = samples[sample_id][second_condition]

        first_correct = first_prediction["status"] == "ok" and first_prediction["predicted_label"] == correct_label
        second_correct = second_prediction["status"] == "ok" and second_prediction["predicted_label"] == correct_label

        if first_correct and second_correct:
            both_correct = both_correct + 1
        elif first_correct:
            first_only = first_only + 1
        elif second_correct:
            second_only = second_only + 1
        else:
            both_wrong = both_wrong + 1

    print("\n" + title)
    print("Both correct:", both_correct)
    print("Only " + first_name + " correct:", first_only)
    print("Only " + second_name + " correct:", second_only)
    print("Both wrong:", both_wrong)


# Comparing text-only and audio-only predictions
compare_conditions("text_only", "audio_only", "Text-only vs Audio-only comparison:", "text", "audio")

# Comparing the text predictions with and without context
compare_conditions("text_only", "text_context", "Text-only vs Text-context comparison:", "text-only", "text-context")

# Comparing audio predictions with and without context
compare_conditions("audio_only", "audio_context", "Audio-only vs Audio-context comparison:", "audio-only", "audio-context")

# Grouping the samples by conversation
conversation_samples = {}

for sample_id in samples:
    conversation_id = sample_id.split(":")[1]

    if conversation_id not in conversation_samples:
        conversation_samples[conversation_id] = []

    conversation_samples[conversation_id].append(sample_id)

# Checking how many conversations and samples we currently have
total_grouped = 0

for conversation_id in conversation_samples:
    total_grouped = total_grouped + len(conversation_samples[conversation_id])

print("\nTotal conversations:", len(conversation_samples))
print("Total samples grouped:", total_grouped)


# Calculating bootstrap confidence intervals for every condition
random.seed(42)

print("\nBootstrap 95% confidence intervals:")

for condition in conditions:
    conversation_correct = {}

    for conversation_id in conversation_samples:
        correct = 0

        for sample_id in conversation_samples[conversation_id]:
            move_id = sample_id.split(":")[2]
            prediction = samples[sample_id][condition]

            if prediction["status"] == "ok" and prediction["predicted_label"] == true_labels[move_id]:
                correct = correct + 1

        conversation_correct[conversation_id] = correct

    # Repeating the calculation with randomly selected conversations
    bootstrap_accuracies = []
    conversation_list = list(conversation_samples.keys())

    for repeat in range(1000):
        selected = random.choices(conversation_list, k=len(conversation_list))

        total = 0
        correct = 0

        for conversation_id in selected:
            total = total + len(conversation_samples[conversation_id])
            correct = correct + conversation_correct[conversation_id]

        bootstrap_accuracies.append((correct / total) * 100)

    # Finding the 95% confidence interval
    lower = np.percentile(bootstrap_accuracies, 2.5)
    upper = np.percentile(bootstrap_accuracies, 97.5)

    print(condition, "- Bootstrap 95% CI:", round(lower, 2), "% to", round(upper, 2), "%")


# Comparing the accuracy differences using bootstrap
comparisons = [
    ("Text-only vs Audio-only", "text_only", "audio_only"),
    ("Text-context vs Text-only", "text_context", "text_only"),
    ("Audio-context vs Audio-only", "audio_context", "audio_only")
]

random.seed(42)

for title, first_condition, second_condition in comparisons:
    conversation_differences = {}
    observed_difference = 0

    for conversation_id in conversation_samples:
        difference = 0

        for sample_id in conversation_samples[conversation_id]:
            move_id = sample_id.split(":")[2]
            correct_label = true_labels[move_id]

            first_prediction = samples[sample_id][first_condition]
            second_prediction = samples[sample_id][second_condition]

            if first_prediction["status"] == "ok" and first_prediction["predicted_label"] == correct_label:
                difference = difference + 1

            if second_prediction["status"] == "ok" and second_prediction["predicted_label"] == correct_label:
                difference = difference - 1

        conversation_differences[conversation_id] = difference
        observed_difference = observed_difference + difference

    # Repeating the comparison with randomly selected conversations
    bootstrap_differences = []
    conversation_list = list(conversation_samples.keys())

    for repeat in range(1000):
        selected = random.choices(conversation_list, k=len(conversation_list))

        total = 0
        difference = 0

        for conversation_id in selected:
            total = total + len(conversation_samples[conversation_id])
            difference = difference + conversation_differences[conversation_id]

        bootstrap_differences.append((difference / total) * 100)

    # Finding the 95% confidence interval
    lower = np.percentile(bootstrap_differences, 2.5)
    upper = np.percentile(bootstrap_differences, 97.5)

    accuracy_difference = (observed_difference / len(samples)) * 100

    print("\nBootstrap comparison:", title)
    print("Accuracy difference:", round(accuracy_difference, 2), "percentage points")
    print("95% CI:", round(lower, 2), "to", round(upper, 2), "percentage points")
