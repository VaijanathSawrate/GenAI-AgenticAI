# German to English Machine Translation Using Transformer (From Scratch)

## 1. Project Overview

This project implements a **Transformer Encoder-Decoder architecture from scratch using PyTorch** for German-to-English machine translation.

The project demonstrates the internal working of the Transformer architecture, including self-attention, multi-head attention, positional encoding, encoder layers, decoder layers, and autoregressive text generation.

The model is trained and tested using the **Multi30k dataset**, which contains German-English sentence pairs.

## 2. Project Objectives

- Understand the Transformer architecture introduced in the paper *Attention Is All You Need*.
- Implement the Transformer encoder and decoder using PyTorch.
- Understand scaled dot-product attention and multi-head attention.
- Implement positional encoding to capture word positions.
- Train a neural machine translation model.
- Generate English translations from German input sentences.

## 3. Transformer Architecture

The project follows the Encoder-Decoder Transformer architecture.

### Architecture Flow

```text
German Input Sentence
        |
        v
   Tokenization
        |
        v
  German Vocabulary
        |
        v
   Token Embedding
        |
        v
 Positional Encoding
        |
        v
  Transformer Encoder
        |
        v
  Encoder Representations
        |
        v
  Transformer Decoder
        |
        v
  Linear + Softmax
        |
        v
 English Predicted Tokens
        |
        v
   English Translation
```

### Main Components

| Component | Description |
|---|---|
| Tokenization | Converts sentences into individual tokens. |
| Vocabulary | Maps tokens to numerical IDs. |
| Token Embedding | Converts token IDs into dense vectors. |
| Positional Encoding | Adds positional information to embeddings. |
| Self-Attention | Identifies relationships between tokens. |
| Multi-Head Attention | Learns different relationships simultaneously. |
| Feed Forward Network | Applies transformations to token representations. |
| Encoder | Processes the German input sentence. |
| Decoder | Generates the English output sequence. |
| Linear Layer | Maps decoder outputs to vocabulary scores. |
| Softmax | Converts scores into probability distributions. |

## 4. Dataset

This project uses the **Multi30k German-English dataset**.

The dataset contains parallel German and English sentences for machine translation.

Dataset files:

```text
data/
├── train.de.gz
├── train.en.gz
├── val.de.gz
├── val.en.gz
├── test_2016_flickr.de.gz
└── test_2016_flickr.en.gz
```

- Training dataset: Used to train the Transformer.
- Validation dataset: Used to monitor validation loss.
- Test dataset: Used to generate sample translations.

The dataset files are included in the project repository.

## 5. Technologies Used

- Python 3.11
- PyTorch
- spaCy
- NumPy
- tqdm
- Jupyter Notebook

## 6. Project Structure

```text
transformer_from_scratch/
│
├── README.md
├── requirements.txt
│
├── notebooks/
│   └── updated_transformer_from_scratch_code.ipynb
│
├── data/
│   ├── train.de.gz
│   ├── train.en.gz
│   ├── val.de.gz
│   ├── val.en.gz
│   ├── test_2016_flickr.de.gz
│   └── test_2016_flickr.en.gz
│
└── models/
    └── (trained model checkpoints are stored locally)
```

## 7. Model Configuration

The notebook currently uses the following configuration:

| Parameter | Value |
|---|---:|
| Model Architecture | Transformer Encoder-Decoder |
| Embedding Dimension | 256 |
| Number of Attention Heads | 8 |
| Number of Encoder Layers | 3 |
| Number of Decoder Layers | 3 |
| Feed Forward Dimension | 512 |
| Dropout | 0.1 |
| Maximum Sequence Length | 100 |
| Batch Size | 32 |
| Learning Rate | 0.0001 |
| Optimizer | Adam |
| Loss Function | Cross Entropy Loss |
| Gradient Clipping | 1.0 |
| Number of Epochs | 1 |

**Note:** These are the current notebook settings. One epoch is a demonstration configuration; additional training and evaluation are needed to assess translation quality.

## 8. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/VaijanathSawrate/GenAI-AgenticAI.git
```

### Step 2: Navigate to the project

```bash
cd GenAI-AgenticAI/transformer_from_scratch
```

### Step 3: Create a virtual environment

```bash
python -m venv env
```

Activate on Windows:

```powershell
env\Scripts\activate
```

Activate on Linux/macOS:

```bash
source env/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Download spaCy language models

```bash
python -m spacy download de_core_news_sm
python -m spacy download en_core_web_sm
```

The notebook includes a whitespace-tokenization fallback if the spaCy models are unavailable.

## 9. Running the Project

Open Jupyter Notebook:

```bash
jupyter notebook
```

Navigate to:

```text
notebooks/updated_transformer_from_scratch_code.ipynb
```

Run the notebook cells sequentially.

The notebook performs:

1. Dataset loading.
2. German and English tokenization.
3. Vocabulary creation.
4. Dataset preparation and padding.
5. Transformer model initialization.
6. Model training.
7. Validation loss calculation.
8. Sample German-to-English translation.

**Important:** The notebook currently uses Google Colab-style dataset paths such as `/content/data/`. Update these paths to your local `data/` directory when running on Windows.

## 10. Translation Example

Input:

```text
Guten Morgen
```

Expected translation:

```text
Good morning
```

This is an illustrative translation example, not a guaranteed output from the trained model.

## 11. Training and Model Saving

The model uses:

- Adam optimizer.
- Cross Entropy Loss.
- Padding token exclusion from loss calculation.
- Gradient clipping to prevent exploding gradients.
- Validation loss to monitor training performance.

The best model checkpoint is saved as:

```text
transformer-translation-model.pt
```

Model checkpoints are excluded from GitHub using `.gitignore` to keep the repository lightweight. They can be regenerated by running the training notebook.

## 12. Future Enhancements

- Train for more epochs and tune hyperparameters.
- Implement beam search instead of greedy decoding.
- Evaluate translation quality using BLEU score.
- Add attention visualization.
- Implement learning rate scheduling and warm-up.
- Experiment with different embedding dimensions and attention heads.
- Add support for additional language pairs.
- Deploy the trained model using FastAPI.
- Build a simple web interface for translation.

## 13. Learning Outcomes

Through this project, the following concepts are explored:

- Transformer architecture fundamentals.
- Self-attention and multi-head attention.
- Encoder-decoder architecture.
- Positional encoding.
- Sequence-to-sequence learning.
- Neural machine translation.
- Autoregressive text generation.
- PyTorch model training and inference.

## 14. References

- [Attention Is All You Need – Original Transformer Paper](https://arxiv.org/abs/1706.03762)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [spaCy Documentation](https://spacy.io/)
- [Multi30k Dataset](https://github.com/multi30k/dataset)

---

**Author:** Vaijanath Sawrate

**Repository:** [GenAI-AgenticAI](https://github.com/VaijanathSawrate/GenAI-AgenticAI)
