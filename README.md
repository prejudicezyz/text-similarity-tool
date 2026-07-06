# text-similarity-tool
A lightweight semantic search tool that retrieves the most similar text passages using sentence embeddings and cosine similarity, without relying on large language models.

# Semantic Search Engine (TF-IDF + Streamlit)

This project is a lightweight semantic search system built using TF-IDF vectorization and a Streamlit-based web interface.

It demonstrates how traditional NLP methods can be used to build a basic text retrieval system without deep learning models.

---

## Overview

The system allows users to input a query and retrieve the most relevant sentences from a predefined text corpus.

The goal is to implement a simple and interpretable semantic search pipeline.

---

## Method

- Text representation: TF-IDF (Term Frequency–Inverse Document Frequency)
- Similarity metric: Cosine similarity
- Retrieval method: Top-k ranking based on similarity scores
- Interface: Streamlit

This approach is fully CPU-based and does not require deep learning frameworks or GPU support.

---

## Features

- Interactive web interface
- Fast text retrieval
- Adjustable top-k results
- Lightweight implementation with minimal dependencies

---

## Project Structure

app.py Streamlit application
requirements.txt Project dependencies
README.md Project documentation

---

## Installation

pip install -r requirements.txt

---

## Run

streamlit run test1.py


---

## Notes

This project uses a classical NLP approach and can serve as a baseline for more advanced embedding-based retrieval systems.
