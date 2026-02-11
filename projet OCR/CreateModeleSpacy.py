import spacy
import random
import json
from spacy.training import Example
from spacy.training.iob_utils import offsets_to_biluo_tags

# Initialize blank French model
nlp = spacy.blank("fr")

# Define label mapping
map_labels = {
    "Sous-Total H.T.": "TOTAL_NET_HT",
    "TOTAL NET HT": "TOTAL_NET_HT",
    "Montant HT": "TOTAL_NET_HT",
    "Montant T.T.C": "TOTAL_TTC",
    "MONTANT TTC": "TOTAL_TTC",
    "TOTAL TTC": "TOTAL_TTC",
    "TVA": "TVA",
    "T.T.C": "TOTAL_TTC",
    "T.V.A": "TVA",
    "TOTAL": "TOTAL_TTC",
}

def load_train_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def check_alignment(nlp, text, entities):
    doc = nlp.make_doc(text)
    biluo_tags = offsets_to_biluo_tags(doc, entities)
    if biluo_tags.count('-') > 0:
        for i, tag in enumerate(biluo_tags):
            if tag == '-':
                print(f"Misalignment at position {i}: '{doc[i]}' in text '{text}'")
        return False
    return True

def train_model(train_data):
    # Check if 'ner' is not in the pipeline
    if "ner" not in nlp.pipe_names:
        # Add the 'ner' component to the pipeline
        ner = nlp.add_pipe("ner", last=True)

    # Add labels to the NER model with mapping
    for item in train_data:
        for ent in item["entities"]:
            label = map_labels.get(ent["label"], ent["label"])  # Use mapped label if available
            ner.add_label(label)

    # Prepare the training data
    train_examples = []
    for item in train_data:
        text = item["text"]
        entities = [(ent["start"], ent["end"], map_labels.get(ent["label"], ent["label"])) for ent in item["entities"]]
        if check_alignment(nlp, text, entities):
            train_examples.append(Example.from_dict(nlp.make_doc(text), {"entities": entities}))
        else:
            print(f"Warning: Misaligned entities in text: {text}")

    # Training loop
    other_pipes = [pipe for pipe in nlp.pipe_names if pipe != 'ner']
    with nlp.disable_pipes(*other_pipes):
        optimizer = nlp.begin_training()
        for itn in range(40):
            print(f"Starting iteration {itn}")
            random.shuffle(train_examples)
            losses = {}
            for example in train_examples:
                try:
                    nlp.update([example], drop=0.2, sgd=optimizer, losses=losses)
                except Exception as e:
                    print(f"Error on sample: {e}")

            print(losses)

# Load training data
train_data = load_train_data("training_data3.json")

# Train the model
train_model(train_data)

# Save the trained model to disk
nlp.to_disk("C:\\Solution\\Stage\\TrainedModel")
