# Twitter Emotion Classification Benchmark

**Author:** Reese (Reezy) Hudson  
**Tools:** Python, scikit-learn, Hugging Face Datasets, PyTorch, Transformers, Sentence Transformers, NumPy, Matplotlib

## Overview

Understanding the meaning behind an expression of emotion is more complex than separating text into positive and negative sentiment. This project evaluates several natural language processing strategies for assigning short English-language social media posts to six emotion categories. It compares supervised classifiers, semantic similarity, and instruction-based language models to examine how modeling choices affect performance, particularly when the target classes are unevenly represented.

The original analysis was completed in undergraduate Applied AI coursework at the University of Tennessee, Knoxville. The repository preserves the recorded seven-approach benchmark and provides a reproducible command-line workflow. A lightweight TF-IDF comparison has been added for convenient local evaluation.

## Dataset

The [DAIR.AI Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion) contains English Twitter messages labeled with one of six emotions. The official split configuration has 16,000 training examples, 2,000 validation examples, and 2,000 test examples. The original analysis used the training and test splits; the validation split was not used in its reported comparison.

| Label ID | Emotion | Training examples | Test examples |
|---:|---|---:|---:|
| 0 | Sadness | 4,666 | 581 |
| 1 | Joy | 5,362 | 695 |
| 2 | Love | 1,304 | 159 |
| 3 | Anger | 2,159 | 275 |
| 4 | Fear | 1,937 | 224 |
| 5 | Surprise | 572 | 66 |
| | **Total** | **16,000** | **2,000** |

![Original training class distribution](figures/class_distribution.png)

Joy and sadness together account for nearly two-thirds of training examples. Surprise has comparatively few examples, making overall accuracy alone insufficient to assess the quality of a classifier.

### Data dictionary

| Field | Definition |
|---|---|
| `text` | English-language social media post |
| `label` | Integer from 0 to 5 corresponding to the emotion categories above |

The dataset is loaded automatically from Hugging Face. Raw posts are not distributed in the repository. The dataset card limits use to education and research; this project is an educational analysis, not a production classifier.

## Methods

### Original coursework

- **Task-specific transformer:** a pretrained emotion-classification checkpoint based on DistilRoBERTa. The model's output labels were mapped to the dataset labels. Its neutral and disgust predictions were mapped to joy and anger, respectively; the checkpoint offers no love output.
- **Semantic embeddings plus logistic regression:** generate 768-dimensional MPNet sentence embeddings, then fit a logistic classifier on labeled training examples.
- **Balanced logistic regression:** repeat the embedding-based classifier while weighting less frequent classes more heavily.
- **Zero-shot description similarity:** assign each post to the emotion description with the highest cosine similarity.
- **Class centroid similarity:** calculate one mean embedding per emotion using training examples and predict the nearest centroid.
- **FLAN-T5 small and large:** prompt the two instruction-tuned models to produce a single emotion label. Unrecognized outputs are counted and mapped to joy, the largest training class.

### Local extension

The default command-line run trains two additional TF-IDF logistic regression classifiers, with and without balanced class weights. This is a new baseline designed for local reproducibility, not a result of the original notebook. It does not require downloading transformer weights.

## Original recorded benchmark

All values below come from the saved notebook. They are displayed to three decimal places. The task-specific checkpoint's accuracy was unavailable in the saved output and is not estimated.

| Approach | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| DistilRoBERTa emotion checkpoint* | — | 0.699 | 0.807 |
| MPNet + logistic regression | 0.676 | 0.563 | 0.664 |
| MPNet + balanced logistic regression | 0.617 | 0.559 | 0.634 |
| Description similarity | 0.471 | 0.401 | 0.484 |
| Class centroids | 0.518 | 0.466 | 0.537 |
| FLAN-T5 small | 0.536 | 0.467 | 0.551 |
| FLAN-T5 large | 0.611 | 0.590 | 0.623 |

![Comparison of original macro and weighted F1 scores](figures/benchmark_comparison.png)

\*The [DistilRoBERTa model card](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) lists the 2018 Emotion dataset among its training sources. Its test-set independence cannot be established, and the reported score should not be interpreted as an unbiased head-to-head comparison.

### Findings

- MPNet with standard logistic regression had the highest recorded accuracy among methods with available accuracy, excluding the potentially overlapping task-specific checkpoint.
- Giving minority classes more weight increased recall for love (0.321 to 0.572) and surprise (0.197 to 0.591), but reduced accuracy overall and slightly reduced macro F1.
- The larger FLAN-T5 model improved macro F1 over its smaller counterpart (0.590 versus 0.467). It also attained the highest recorded macro F1 among the six alternatives to the potentially overlapping checkpoint.
- Description-only zero-shot similarity had the lowest recorded macro F1. The class-centroid approach improved on that baseline by using labeled examples.

![MPNet logistic regression confusion matrix](figures/embedding_logistic_confusion.png)

![Balanced MPNet logistic regression confusion matrix](figures/balanced_logistic_confusion.png)

![FLAN-T5 large confusion matrix](figures/flan_large_confusion.png)

The confusion matrices are normalized by true class. This makes it possible to compare recall across emotion categories despite their differing sample counts.

## Evaluation

Accuracy measures the overall proportion of correct predictions. Macro F1 gives each class equal weight, while weighted F1 accounts for differences in class support. Per-class precision, recall, and F1 provide additional insight into the specific trade-offs created by class imbalance.

An independent validation set and broader external testing would be necessary before making strong model selection or generalization claims. Pretrained language models may have encountered test examples during their original training. The labels describe categories attached to text and should not be treated as verified facts about a person's emotional state.

## Reproduce locally

Use Python 3.11–3.13. The default workflow is deliberately small and uses CPU-based models. Internet access is needed on the first run for the dataset and dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py
```

This trains the new TF-IDF baseline models and saves metrics, normalized confusion matrices, a class distribution chart, a comparison chart, and a run summary to `results/`.

To use a local dataset copy instead, supply a directory containing `train.csv` and `test.csv` with `text` and `label` columns:

```bash
python benchmark.py --local-dir data
```

### Optional transformer benchmark

To reproduce additional original approaches, install the optional dependency set:

```bash
python -m pip install -r requirements-transformers.txt
python benchmark.py --suite embeddings
```

To run the entire suite, including the task-specific checkpoint and both FLAN-T5 variants:

```bash
python benchmark.py --suite all
```

The optional suite downloads large model checkpoints and can take considerable time on a CPU. Use a compatible GPU environment or Google Colab for the full experiment. The local workflow automatically selects CUDA where available and otherwise uses CPU; additional packages and model versions may influence results. The original notebook can also be opened in Colab.

Run the local unit tests:

```bash
python -m unittest discover -s tests
```

## Repository structure

| Path | Contents |
|---|---|
| `notebooks/emotion_classification.ipynb` | Original coursework methodology and saved metrics |
| `benchmark.py` | Local baseline and optional original-method benchmark |
| `figures/` | Original confusion matrices, class counts, recorded metrics, and summary figure |
| `docs/model_card.md` | Model scope, dataset provenance, and evaluation caveats |
| `tests/` | Data validation and local baseline tests |
| `requirements.txt` | Lightweight dependencies |
| `requirements-transformers.txt` | Optional deep-learning dependencies |
| `results/` | Locally generated outputs (ignored by Git) |

## References

- Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018). [CARER: Contextualized Affect Representations for Emotion Recognition](https://aclanthology.org/D18-1404/). EMNLP.
- [DAIR.AI Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion)
- [Emotion English DistilRoBERTa](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base)
- [MPNet sentence-transformer model](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)
- [FLAN-T5 small](https://huggingface.co/google/flan-t5-small) and [large](https://huggingface.co/google/flan-t5-large)

Original lab objectives and guidance were provided as part of undergraduate Applied AI coursework. The coursework notebook retains that attribution. Raw illustrative posts and stale progress widgets have been omitted from its saved outputs.
