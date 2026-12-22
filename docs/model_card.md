# Model evaluation card

**Author:** Reese (Reezy) Hudson

## Scope
This educational study compares supervised, pretrained, similarity-based, and instruction-based approaches for classifying short English texts into six predefined emotion categories. The original coursework benchmark and added local TF-IDF baseline are separate experiments.

## Data and evaluation
DAIR.AI Emotion, split configuration: 16,000 train, 2,000 validation, and 2,000 test examples. The notebook and local workflow use the train and test partitions; neither uses the validation partition for hyperparameter tuning. The dataset is imbalanced, so macro F1 and class-level metrics complement accuracy and weighted F1. Original metrics are archived to the precision saved in the notebook.

The DistilRoBERTa checkpoint's model card documents training on the 2018 Emotion dataset, so possible train/test overlap limits the meaning of its benchmark. The checkpoint has seven output categories, none corresponding to love. The original neutral-to-joy and disgust-to-anger mappings are approximations, not validated emotion equivalences. Other pretrained models' complete data exposure is also unknown. No claim of fully independent cross-model evaluation is made.

## Intended use
Educational experiments in NLP, class imbalance, supervised learning, and model evaluation. The source dataset is designated for educational and research use only.

## Not intended for
Mental health diagnosis; assessing actual personal emotion; employment, credit, or other high-stakes decisions; surveillance; or commercial deployment. Short text can be ambiguous, sarcastic, and culturally dependent. Model outputs reflect learned associations and labels, not verified internal experiences.

## Reproducibility
The original notebook preserves recorded metrics and charts; raw example posts and stale widgets are omitted. The local workflow trains new TF-IDF baselines by default. The optional suite reruns the original model families using current packages and checkpoint downloads, which may produce different scores. No model weights or raw social media data are redistributed. Local tests validate input parsing and baseline fitting; they do not validate full transformer evaluation.
