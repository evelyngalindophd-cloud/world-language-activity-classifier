# LinkedIn post draft

Can a traditional machine-learning model distinguish language practice from
genuine communication?

I built a small NLP experiment to find out.

I created 60 original world-language activity directions and labeled them as
either skill-building or communicative. I then trained a TF-IDF and logistic-
regression classifier and evaluated it using five-fold stratified
cross-validation.

The model achieved 96.7% accuracy and a 96.7% macro F1 score, correctly
classifying 58 of the 60 examples.

The two errors were more revealing than the headline score. The model treated
two controlled-practice activities containing words such as “write” and
“listen” as communicative. That exposed an important curriculum-classification
problem: modality does not determine purpose. Students can write or listen
without exchanging or interpreting a meaningful message.

This is a proof of concept using a small, constructed dataset, so the result
does not represent expected production performance. A credible next step would
require a larger independently labeled dataset, subject-matter-expert agreement
measures, and human review for ambiguous classifications.

The experiment reinforced something I have seen repeatedly in education AI:
evaluation becomes more useful when we examine why a model is wrong, not only
how often it is right.

[Add project link]

#MachineLearning #NLP #EducationAI #WorldLanguages #ResponsibleAI
