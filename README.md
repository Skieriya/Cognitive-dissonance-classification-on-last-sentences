# Cognitive Dissonance Classification on Last Sentences

This repository implements a computational framework for analyzing and classifying cognitive dissonance in final statements (last sentences). The project utilizes ModernBERT-base embeddings to quantify psychological tension by measuring semantic distance from a baseline "peaceful" state.

## Methodology

The analysis core is based on a scoring algorithm that combines semantic distance, cosine similarity, and linguistic complexity:

```latex
Score = (Distance * log(1 + WordCount)) / (Distance + Similarity)
```

- **Distance**: Euclidean distance between the statement embedding and a reference "peaceful" embedding.
- **Similarity**: Cosine similarity to the same reference.
- **Complexity**: Logarithmic scaling based on word count to account for the impact of statement length.

### Mental States
Based on the calculated dissonance score, statements are classified into one of three categories:
- **Resolved** (Score < 1.3): Statements showing low tension and alignment with the baseline.
- **Justification** (1.3 - 1.6): Statements indicating attempts to rationalize or reconcile conflicting beliefs.
- **High Conflict** (Score > 1.6): Statements exhibiting significant psychological tension and unresolved dissonance.

## Project Structure

The codebase is modularized for clarity and extensibility:

- `data_loading.py`: Handles CSV ingestion and initial validation.
- `preprocessing.py`: Implements text cleaning and feature engineering.
- `model.py`: Contains the `DissonanceModel` class using `ModernBERT`.
- `scoring.py`: Applies the scoring logic and manages result persistence.
- `metrics.py`: Provides statistical analysis, TF-IDF comparisons, and distribution metrics.
- `main.py`: Entry point for the batch processing pipeline.
- `app.py`: Streamlit-based dashboard for interactive visualization.

## Setup and Installation

### Prerequisites
- Python 3.8+
- PyTorch
- Transformers / Sentence-Transformers
- Streamlit
- Pandas, Matplotlib, Seaborn

### Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install torch transformers sentence-transformers streamlit pandas matplotlib seaborn
   ```

## Usage

### Batch Processing
To run the full pipeline and generate results:
```bash
python main.py
```

### Interactive Dashboard
To launch the visualization dashboard:
```bash
streamlit run app.py
```

## Results and Analysis
The system outputs a detailed CSV containing dissonance scores, mental state classifications, and statistical metrics. The dashboard provides visual insights into the distribution of scores and word-level importance (TF-IDF) across different conflict levels.