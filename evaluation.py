import json
from dialogue_data.adapters.hcrc import HCRCAdapter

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

# Storing the correct labels from each conversation
true_labels = {}

for conversation_id in conversation_ids:
    conversation = adapter.load_conversation(conversation_id)

    for utterance in conversation.utterances:
        true_labels[utterance.id] = utterance.label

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
