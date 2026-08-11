# World-Language Activity Classifier

A small, reproducible machine-learning experiment testing whether a traditional
NLP model can distinguish **skill-building** activity directions from
**communicative** activity directions.

## Why this project exists

Curriculum activities can use similar language while asking learners to do very
different kinds of work. For example, “write the plural form of each noun” and
“write a message explaining your preferences” both contain *write*, but only
the second asks a learner to create meaning for an audience and purpose.

This proof of concept tests how well an interpretable baseline can recognize
that distinction.

## Dataset

- 60 original English-language activity directions
- 30 `SKILLBUILDING` examples
- 30 `COMMUNICATIVE` examples
- Created solely for this demonstration
- No student data or proprietary curriculum content

The labels reflect the purpose of each task:

- **Skill-building:** controlled practice of vocabulary, grammar, pronunciation,
  or form without an authentic message, audience, or information need.
- **Communicative:** learners interpret or create meaning to make a decision,
  exchange information, solve a problem, or communicate for an audience.

These working definitions are informed by world-language pedagogy. The project
is not an official ACTFL product, scoring system, or validated instrument.

## Method

The model is a scikit-learn pipeline containing:

1. TF-IDF features using unigrams and bigrams
2. Class-balanced logistic regression
3. Five-fold stratified cross-validation with shuffling and a fixed random seed

Cross-validated predictions ensure that every reported prediction was produced
by a model that did not train on that example.

## Results

| Metric | Result |
| --- | ---: |
| Examples | 60 |
| Accuracy | 96.7% |
| Macro F1 | 96.7% |
| Correctly classified | 58 |
| Misclassified | 2 |

![Confusion matrix](results/confusion_matrix.png)

## What the model got wrong

The model incorrectly classified two skill-building activities as
communicative:

1. “Copy the new vocabulary words and write their English meanings.”
2. “Listen to each isolated word and mark the syllable that receives stress.”

Both errors are instructive. Words such as *write* and *listen* can appear in
either category. A stronger classifier must learn the task's purpose rather
than treating a language modality as evidence of communication.

## Important limitation

The dataset is small, balanced, and constructed. Its examples are more orderly
than directions found across real curriculum products. The 96.7% result is a
proof-of-concept result and should not be presented as expected production
performance. The next credible test would use a larger, independently labeled,
legally shareable dataset and report agreement between subject-matter experts.

## Run the experiment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

The script creates:

- `results/metrics.json`
- `results/cross_validated_predictions.csv`
- `results/errors.csv`
- `results/top_features.csv`
- `results/confusion_matrix.png`

## Portfolio summary

Designed and evaluated an interpretable NLP proof of concept for classifying
world-language activity directions as skill-building or communicative. Created
a balanced demonstration dataset, built a TF-IDF and logistic-regression
pipeline, evaluated it using five-fold stratified cross-validation, and
conducted error analysis to identify cases where modality words obscured the
instructional purpose.

## Responsible-use note

This model should support curriculum review, not replace professional judgment.
Ambiguous or low-confidence classifications would require human review in any
real implementation.
