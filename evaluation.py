import json
from dialogue_data.adapters.hcrc import HCRCAdapter
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Reading the predictions
predictions = []

with open("member2_predictions.jsonl", "r") as file:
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

# Comparing text-only and audio-only predictions
both_correct = 0
text_better = 0
audio_better = 0
both_wrong = 0

for sample_id in samples:
    move_id = sample_id.split(":")[2]
    correct_label = true_labels[move_id]

    text_prediction = samples[sample_id]["text_only"]
    audio_prediction = samples[sample_id]["audio_only"]

    text_correct = text_prediction["status"] == "ok" and text_prediction["predicted_label"] == correct_label
    audio_correct = audio_prediction["status"] == "ok" and audio_prediction["predicted_label"] == correct_label

    if text_correct and audio_correct:
        both_correct = both_correct + 1
    elif text_correct:
        text_better = text_better + 1
    elif audio_correct:
        audio_better = audio_better + 1
    else:
        both_wrong = both_wrong + 1

print("\nText-only vs Audio-only comparison:")
print("Both correct:", both_correct)
print("Only text correct:", text_better)
print("Only audio correct:", audio_better)
print("Both wrong:", both_wrong)


# Comparing the text predictions with and without context
both_correct_text = 0
text_only_better = 0
text_context_better = 0
both_wrong_text = 0

for sample_id in samples:
    move_id = sample_id.split(":")[2]
    correct_label = true_labels[move_id]

    text_prediction = samples[sample_id]["text_only"]
    context_prediction = samples[sample_id]["text_context"]

    text_correct = text_prediction["status"] == "ok" and text_prediction["predicted_label"] == correct_label
    context_correct = context_prediction["status"] == "ok" and context_prediction["predicted_label"] == correct_label

    if text_correct and context_correct:
        both_correct_text = both_correct_text + 1
    elif text_correct:
        text_only_better = text_only_better + 1
    elif context_correct:
        text_context_better = text_context_better + 1
    else:
        both_wrong_text = both_wrong_text + 1

print("\nText-only vs Text-context comparison:")
print("Both correct:", both_correct_text)
print("Only text-only correct:", text_only_better)
print("Only text-context correct:", text_context_better)
print("Both wrong:", both_wrong_text)


# Comparing audio predictions with and without context
both_correct_audio = 0
audio_only_better = 0
audio_context_better = 0
both_wrong_audio = 0

for sample_id in samples:
    move_id = sample_id.split(":")[2]
    correct_label = true_labels[move_id]

    audio_prediction = samples[sample_id]["audio_only"]
    context_prediction = samples[sample_id]["audio_context"]

    audio_correct = audio_prediction["status"] == "ok" and audio_prediction["predicted_label"] == correct_label
    context_correct = context_prediction["status"] == "ok" and context_prediction["predicted_label"] == correct_label

    if audio_correct and context_correct:
        both_correct_audio = both_correct_audio + 1
    elif audio_correct:
        audio_only_better = audio_only_better + 1
    elif context_correct:
        audio_context_better = audio_context_better + 1
    else:
        both_wrong_audio = both_wrong_audio + 1

print("\nAudio-only vs Audio-context comparison:")
print("Both correct:", both_correct_audio)
print("Only audio-only correct:", audio_only_better)
print("Only audio-context correct:", audio_context_better)
print("Both wrong:", both_wrong_audio)
