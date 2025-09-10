# TextSummarizer: Extractive & Abstractive NLP Summarization

## Project Overview
Text summarization is a crucial task in **Natural Language Processing (NLP)** that condenses long articles into shorter, meaningful summaries.  
This project implements two summarization approaches:

- **Extractive Summarization** → selects key sentences directly from the text  
- **Abstractive Summarization** → generates new summaries using deep learning models

Evaluation is performed using **ROUGE** metrics to measure quality against reference summaries.

**Stakeholders Benefiting from This Project:**
- **Readers & Researchers:** quickly grasp insights from long articles  
- **Content Creators:** generate concise summaries for blogs, reports, or news  
- **Organizations:** automate information extraction for decision-making  
- **Academics & Students:** explore NLP summarization techniques

## Dataset & Attributes
- **Source:** `bharath_dataset.csv` → dataset of raw articles  
- **Output:** `summarized_articles.csv` → dataset with generated summaries

**Key Columns:**
- `article` → Original article text  
- `Generated_Summary` → Extractive summary  
- `Abstractive_Summary` → Abstractive summary

(Columns with redundancy or excessive missing values were dropped during preprocessing.)

## Techniques & Models
Two summarization pipelines were developed:

### Extractive Summarization
- Preprocessing: lowercasing, tokenization, stopword removal, lemmatization  
- Features: TF-IDF scores, sentence length, sentence position  
- Pseudo-labeling: top-30% TF-IDF sentence scoring used to create labels  
- Classification: Support Vector Machine (SVM) selects key sentences

### Abstractive Summarization
- Model: Hugging Face DistilBART (`sshleifer/distilbart-cnn-12-6`)  
- Produces fluent, human-like summaries (configurable `min_length` / `max_length`)  
- Uses the `transformers` pipeline for generation

## Evaluation
Summaries are evaluated against reference summaries using **ROUGE-1**, **ROUGE-2**, and **ROUGE-L**.

| Summarization Type | ROUGE-1 (r, p, f) | ROUGE-2 (r, p, f) | ROUGE-L (r, p, f) |
|--------------------|-------------------:|-------------------:|-------------------:|
| **Extractive**     | 0.41, 0.39, 0.40   | 0.28, 0.27, 0.28   | 0.39, 0.38, 0.39   |
| **Abstractive**    | 0.52, 0.50, 0.51   | 0.36, 0.34, 0.35   | 0.49, 0.47, 0.48   |

## Tools & Technologies
- **Python (Google Colab):** Pandas, NumPy, Scikit-learn, NLTK, Torch, Transformers  
- **Models/Packages:** TF-IDF, SVM, Hugging Face DistilBART  
- **Evaluation:** `rouge` package for ROUGE metrics

## Project Workflow
1. **Data Preprocessing:** load articles, clean text, tokenize, lemmatize  
2. **Feature Extraction (Extractive):** TF-IDF + position + length → pseudo-labels  
3. **Train Classifier:** SVM trained on pseudo-labels for sentence selection  
4. **Abstractive Summarization:** generate with DistilBART pipeline  
5. **Evaluation:** compute ROUGE scores and compare methods  
6. **Export:** save results to `summarized_articles.csv`

## Key Results
- **Extractive summaries** are factual and preserve original sentences, but lack fluency.  
- **Abstractive summaries** are more natural and human-like.  
- **ROUGE scores** indicate abstractive summarization performs better overall for this dataset.  
- Pipeline demonstrates end-to-end flow from preprocessing → summarization → evaluation.
