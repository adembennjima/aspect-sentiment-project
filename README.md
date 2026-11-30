# Aspect Sentiment Explorer

An aspect-based sentiment analysis project for English laptop and restaurant reviews. A review can express different opinions about different targets: “The screen is excellent, but the battery is terrible” contains a positive opinion about the screen and a negative one about the battery. The application extracts explicit aspect spans and predicts a polarity for each span.

The explicit pipeline has two fine-tuned RoBERTa-base models. A token classifier extracts aspect terms; a sequence classifier receives an aspect and a sentence with the target marked, then predicts **conflict, negative, neutral, or positive**. The application highlights detected terms, displays model scores, and aggregates predicted sentiment across multiple reviews.

Restaurant reviews can also express an opinion without an explicit target. A separate multilabel RoBERTa model predicts possible SemEval-2016 restaurant category–polarity tuples for such cases. This component was trained and evaluated on `NULL`-target annotations; it is not available for laptop reviews and does not replace explicit extraction.

The repository also contains classical baselines, cross-domain tests, three controlled input ablations, paired bootstrap analysis, and a reviewed taxonomy of 145 sentiment errors. Reported internal and official test results are identified separately below. Model outputs are useful for exploration, but their scores are not calibrated probabilities.

## Installation

Prerequisites: Python 3.12, `pip`, and approximately 3 GB of free space for the three local checkpoints. Training the RoBERTa models requires a CUDA GPU; evaluation and the demo can run on CPU. Docker is optional.

```bash
git clone https://github.com/adembennjima/aspect-sentiment-project.git
cd aspect-sentiment-project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the trained checkpoint directories `aspect_extractor/`, `best_model/`, and `implicit_transformer/` at the repository root before running inference. They contain `model.safetensors`, `config.json`, and tokenizer files; `implicit_transformer/` also contains `labels.json`. Model weights are excluded from the Docker build context and should be distributed separately from Git rather than committed as large binary files. Existing project checkpoint archives can be unpacked at the repository root:

```bash
unzip -o results.zip
unzip -o extraction_results.zip
unzip -o implicit_results.zip
```

The archive commands apply if you have those locally generated archives. A fresh checkout can regenerate the checkpoints by running the training programs below on a CUDA GPU and copying their output directories back to the repository root.

**Checkpoint download:** the three trained-model archives are in the [ABSA model checkpoints folder on Google Drive](https://drive.google.com/drive/folders/1_KaQtCIvb2rxJdyq7Pwzo4nPRMnZVlmX?usp=sharing). Download `results.zip`, `extraction_results.zip`, and `implicit_results.zip` into the repository root, then run the three `unzip` commands above. The extracted folders are `best_model/`, `aspect_extractor/`, and `implicit_transformer/`. The repository excludes these large weights; do not commit the archives or model directories to Git. Without the checkpoints, the datasets, results, and analysis notebooks remain inspectable, but the model demo requires these downloads or retraining.

## Dataset

The project uses [SemEval-2014 Task 4](https://alt.qcri.org/semeval2014/task4/index.php?id=data-and-tools) English laptop and restaurant reviews for explicit aspect terms and sentiment, and [SemEval-2016 Task 5](https://alt.qcri.org/semeval2016/task5/) English restaurant reviews for category–polarity opinions with `NULL` targets. Download the official training and gold test XML files from the task pages and place them in the following locations:

| Dataset | Training XML | Gold test XML |
| --- | --- | --- |
| 2014 laptop | `data/raw/semeval2014/Laptop_Train_v2.xml` | `data/raw/semeval2014/Laptops_Test_Gold.xml` |
| 2014 restaurant | `data/raw/semeval2014/Restaurants_Train_v2.xml` | `data/raw/semeval2014/Restaurants_Test_Gold.xml` |
| 2016 restaurant | `data/raw/semeval2016/ABSA16_Restaurants_Train_SB1_v2.xml` | `data/raw/semeval2016/EN_REST_SB1_TEST.xml.gold` |

| Corpus | Train sentences | Train annotations | Test sentences | Test annotations |
| --- | ---: | ---: | ---: | ---: |
| SemEval-2014 laptop | 3,045 | 2,358 explicit terms | 800 | 654 explicit terms |
| SemEval-2014 restaurant | 3,041 | 3,693 explicit terms | 800 | 1,134 explicit terms |
| SemEval-2016 restaurant | 2,000 | 2,507 opinions, 627 `NULL` | 676 | 859 opinions, 209 `NULL` |

The 2014 term polarities are conflict, negative, neutral, and positive. The 2016 restaurant component uses its own category–polarity label space. The XML parsers retain sentences without explicit terms, validate character offsets, and write JSONL files to `data/processed/`. The internal split is grouped by sentence, so aspect instances from the same sentence never cross train, validation, and test. Official gold test files are separate from the internal split.

```bash
python -m src.preprocessing
python -m src.preprocessing_2016
python data/scripts/build_extraction_splits.py
python data/scripts/build_implicit_splits.py
```

The sentiment classifier uses `data/processed/aspect_sentiment_train.csv` and `data/processed/splits.json`. For the original standalone training programs, copies of these files also reside under `data/`. The extraction split contains 4,282 training, 897 validation, and 907 internal test sentences. The implicit split uses 1,554 training and 446 validation sentences from the 2016 training XML.

## Model architecture

| Component | Approach | Input and output |
| --- | --- | --- |
| Explicit extraction baseline | Training-term lexicon | Sentence → exact aspect spans |
| Explicit extractor | RoBERTa-base token classifier with BIO tags | Sentence → exact aspect spans |
| Sentiment baseline | TF-IDF and logistic regression | Sentence and gold aspect → one of four polarities |
| Sentiment model | RoBERTa-base sequence classifier | Aspect and marked sentence → one of four polarities |
| Implicit baseline | TF-IDF multilabel logistic regression | Restaurant sentence → possible `NULL` category–polarity tuples |
| Implicit model | RoBERTa-base multilabel classifier | Restaurant sentence → possible `NULL` category–polarity tuples |

For explicit sentiment, the sentence classifier receives a pair `(aspect, marked sentence)`, where `[TARGET]` and `[/TARGET]` surround the annotated span. Training uses seed 42, four epochs, batch size 8, maximum sequence length 160, AdamW at `2e-5`, gradient clipping at 1.0, and selects the checkpoint with the best validation macro F1. The implicit classifier selects a threshold on its validation set; the saved threshold used on the official test is 0.85. See the corresponding training scripts for the remaining settings and checkpoint selection.

`configs/config.yaml` records the settings of the existing scripts. The current training programs define their own constants and do not parse this YAML file; update both if you change a setting.

## Training

Training scripts for the transformer checkpoints require CUDA. Run them from the repository root, for example in a Colab GPU runtime after uploading the required input data. Copy the saved checkpoint directories back before local evaluation.

```bash
python train_baseline.py
python train_transformer.py
python models/advanced.py
python models/implicit.py
python models/implicit_advanced.py
```

`models/ablations.py` trains three independent sentiment variants on the same internal split: without target markers, without the aspect prefix, and with sentence-only input. `cross_domain_baseline.py` and `cross_domain_transformer.py` compare training on one 2014 domain with evaluation on the other. Model selection uses source-domain validation for the cross-domain experiments. The actual runs and metrics are preserved in `training_history.json`, `extraction_history.json`, `implicit_training_history.json`, `ablation_results.json`, and `cross_domain_results.json`.

The shared launcher checks inputs without starting training, or starts one of the three existing GPU scripts:

```bash
python -m src.training extraction --check
python -m src.training sentiment --check
python -m src.training implicit --check
# Omit --check to start the selected GPU training job.
```

For a small, CPU-only hyperparameter comparison of the **classical sentiment baseline** on the internal validation split, run `python models/hyperparameters.py`. The script tests unigram versus unigram-plus-bigram TF-IDF and logistic-regression `C` in {0.1, 1, 10}; it never accesses the internal or official test labels. Its recorded results are in `hyperparameter_results.json`:

| TF-IDF n-grams | C=0.1 | C=1 | C=10 |
| --- | ---: | ---: | ---: |
| Unigrams | 0.387 | 0.397 | **0.419** |
| Unigrams + bigrams | 0.395 | 0.396 | 0.417 |

These are **validation macro F1** scores for six newly fitted classical baselines. The original final-test baseline and saved RoBERTa checkpoint were not changed; their scores in the evaluation table below come from a different split, so the numbers should not be compared directly.

## Evaluation

Use macro F1 to give the four sentiment classes equal weight despite imbalance. Exact-span extraction F1 requires both aspect boundaries to match the gold annotation. Complete-pipeline F1 requires the predicted span **and** its polarity to match. The implicit task uses precision, recall, and F1 over predicted category–polarity tuples. These are different tasks and their F1 scores should not be compared as if they measured the same output.

```bash
python evaluate_final.py
python -m src.evaluation
python -m src.evaluate_implicit
python -m src.evaluate_implicit_advanced
python -m src.evaluate_pipeline
python -m src.significance
```

### Recorded results

| Task and evaluation set | Baseline F1 | RoBERTa F1 | Further result |
| --- | ---: | ---: | --- |
| Explicit extraction, 2014 laptop official test | 0.532 lexicon | **0.834** | P=0.849, R=0.820 |
| Explicit extraction, 2014 restaurant official test | 0.639 lexicon | **0.901** | P=0.893, R=0.908 |
| Gold-aspect sentiment, internal test (906 instances) | 0.515 TF-IDF macro | **0.738** macro | RoBERTa accuracy 0.84 |
| Implicit restaurant tuples, 2016 official test | 0.278 TF-IDF | **0.482** | P=0.532, R=0.440; majority-label F1=0.140 |
| Complete explicit pipeline, 2014 laptop official test | — | **0.669** | Exact sentence accuracy 0.749 |
| Complete explicit pipeline, 2014 restaurant official test | — | **0.759** | Exact sentence accuracy 0.723 |

The paired bootstrap for gold-aspect sentiment resamples 527 sentence groups (906 aspect rows): macro F1 improvement over the TF-IDF baseline is **0.224**, with a 95% bootstrap interval of **[0.154, 0.289]**. This interval is for the internal sentiment test comparison, not the official end-to-end pipeline.

The application shows explicit predictions together with possible implicit restaurant category opinions. The official 2014 explicit tests support exact `(start, end, polarity)` end-to-end scoring, while the 2016 `NULL` test supports category–polarity scoring. A combined cross-year metric is not reported because the annotation schemas and test sentences differ.

| Sentiment input, same validation split | Best macro F1 |
| --- | ---: |
| Original: aspect plus marked sentence | 0.604 |
| No target markers | 0.609 |
| No aspect prefix | 0.590 |
| Sentence only | 0.503 |

The 0.005 difference between the original and the no-marker variant is too small to support a claim that target markers help. Sentence-only input performs substantially worse on this validation split. Cross-domain sentiment macro F1 is 0.60 for laptop→restaurant and 0.68 for restaurant→laptop with RoBERTa, compared with 0.37 in each direction for the classical baseline.

The reviewed error analysis covers all 145 RoBERTa mistakes on the internal gold-aspect sentiment test. The largest descriptive categories are distant or implicit evidence (32), aspect attribution (30), negation scope (20), conflict boundary (18), and neutral/evaluative ambiguity (17). See `error_analysis_evidence.md` and `error_taxonomy_reviewed.csv` for definitions, counts, and examples. These categories describe observed errors; they do not establish their causes. Some gold labels are debatable.

## Interactive demo

```bash
streamlit run app.py
```

Open the local address printed by Streamlit. Select laptop or restaurant, choose an example or type a review, and click **Analyze**. A `.txt` upload accepts one review per line. The page highlights explicit targets, shows sentiment scores and aggregate counts, and reports average inference time and local model size. Implicit category predictions appear only for restaurant reviews. Blank or invalid input produces a message rather than a prediction. For a terminal-only explicit pipeline, run `python -m src.inference`.

Suggested checks:

- Laptop: `The screen is excellent, but the battery is terrible.` → screen positive, battery negative.
- Restaurant: `The experience was wonderful.` → possible implicit `RESTAURANT#GENERAL` positive.

These are demonstration examples, not benchmark items or guarantees for other wording.

## Docker

Docker Desktop must be running. The build excludes the local model checkpoints, which are mounted read-only at runtime. Run these commands from the repository root after placing all three checkpoint directories there:

```bash
docker build -t absa-demo .
docker run --rm -p 8501:8501 \
  -v "$PWD/best_model:/app/best_model:ro" \
  -v "$PWD/aspect_extractor:/app/aspect_extractor:ro" \
  -v "$PWD/implicit_transformer:/app/implicit_transformer:ro" \
  absa-demo
```

Visit `http://localhost:8501`. If port 8501 is busy on the host, change the first port mapping to `-p 18501:8501` and visit `http://localhost:18501`. The Docker image was tested with both sample reviews above.

## Project structure

```text
aspect-sentiment-project/
├── app.py                         # Streamlit demo
├── Dockerfile
├── requirements.txt
├── README.md
├── report.pdf                     # Technical report
├── configs/config.yaml            # Recorded hyperparameters and data paths
├── notebooks/                     # Reproducible exploration and result analysis
├── data/
│   ├── raw/semeval2014/          # Official 2014 XML
│   ├── raw/semeval2016/          # Official 2016 XML
│   ├── processed/                # Converted JSONL, CSV, split indices
│   └── scripts/                  # Split builders
├── models/                       # Training, baselines, utilities and tuning comparison
├── src/                          # Preprocessing, training launcher, evaluation and inference
├── tests/test_model.py           # Data, metrics, and forward-pass checks
├── best_model/                    # Local sentiment checkpoint (separate artifact)
├── aspect_extractor/              # Local extraction checkpoint (separate artifact)
├── implicit_transformer/         # Local implicit checkpoint (separate artifact)
├── error_analysis_evidence.md
├── hyperparameter_results.json
└── *_results.json                # Recorded experiments
```

Run the checks with:

```bash
python -m unittest discover -s tests -v
```

The saved-checkpoint forward-pass check is skipped when the optional `best_model/` directory is absent from a fresh clone. A small four-label RoBERTa forward-pass check, the data checks and the recorded-metric check still run. With the checkpoint installed, the saved-model check runs as well.

## Limitations and future work

The explicit extractor may miss unseen or unusually phrased aspects; errors in extraction propagate to polarity prediction. Conflict is rare, and aspect sentiment can be ambiguous when a sentence discusses several targets, negation, or comparisons. The implicit branch handles SemEval-2016 restaurant `NULL`-target categories only; it does not infer implicit laptop aspects. Model scores are uncalibrated, and an error taxonomy based on one test set should not be generalized to other review sources without new evaluation.

Future work includes stronger calibration, end-to-end evaluation of combined explicit and implicit restaurant outputs in a common annotation scheme, more robust category detection, and domain adaptation. A larger independently annotated test set would support more reliable conclusions for rare categories and conflict labels. Avoid treating automated sentiment labels as definitive judgments about a product or business.

## References

- Pontiki et al. (2014), [SemEval-2014 Task 4: Aspect Based Sentiment Analysis](https://aclanthology.org/S14-2004/).
- Pontiki et al. (2016), [SemEval-2016 Task 5: Aspect Based Sentiment Analysis](https://aclanthology.org/S16-1002/).
- Liu et al. (2019), [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692).

