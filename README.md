# Amazon Review Sentiment Analysis

I built a model that reads an Amazon review and predicts whether it is **positive or negative**.

**Tools:** Python, pandas, scikit-learn, matplotlib, PyTorch (for DistilBERT)

![Model comparison](images/model-comparison.png)

## Why

Online stores get thousands of reviews every day. If negative reviews can be flagged automatically, the support team can respond to unhappy customers faster.

## What I did

1. Loaded the Amazon Reviews dataset from Kaggle (about 4 million reviews labelled positive or negative).
2. Cleaned the text and turned the words into numbers with TF-IDF.
3. Trained and compared a few models: logistic regression, linear SVM, and DistilBERT (a deep learning model).
4. Tested the best model on 400,000 reviews it had never seen before.

## What I found

- The best model got about **90% accuracy** on the unseen reviews.
- The simple model (linear SVM) did slightly **better** than the deep learning model and trained in seconds instead of more than 20 minutes.
- Adding more training data helped more than switching to a more complex model.
- The model struggles with negation like *"not good"* and with sarcasm.

## What I learned

A bigger, more complicated model is not always better. For this task, a simple model was faster, cheaper, and easier to explain.

## Files

- [`final_notebook_executed.ipynb`](final_notebook_executed.ipynb): full analysis with outputs
- [`Amazon_Sentiment_Architecture.pptx`](Amazon_Sentiment_Architecture.pptx): presentation slides

**Data:** [Amazon Reviews for Sentiment Analysis (Kaggle)](https://www.kaggle.com/datasets/bittlingmayer/amazonreviews). The data files are too large to store here.

---
*Class project, M.S. Data Analytics & Visualization, Yeshiva University (Spring 2026)*
