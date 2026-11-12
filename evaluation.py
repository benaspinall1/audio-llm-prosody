import json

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
