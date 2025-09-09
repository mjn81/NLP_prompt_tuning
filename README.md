# Soft vs. Hard Prompting for Sentiment Analysis

This repository contains the implementation, experiments, and results for a comparative study of **Soft Prompt Tuning** and **Hard Prompting** applied to sentiment analysis on the **Yelp Reviews dataset**. The work is based on the report *A Comparative Study of Soft and Hard Prompting for Sentiment Analysis* (June 29, 2025) by *Mohammad Javad Najafi*.

---

## 📌 Project Overview

### 🔹 Task: Sentiment Analysis
- **Dataset**: Yelp Reviews (train: 10,000 | val: 2,000 | test: 2,000).  
- **Classes**: Negative (1–2 stars), Neutral (3 stars), Positive (4–5 stars).  
- Preprocessing included class mapping and handling class imbalance.

---

### 🔹 Method 1: Soft Prompt Tuning with BERT
- **Approach**: Parameter-Efficient Fine-Tuning (PEFT).  
- **Model**: Frozen `bert-base-uncased` + 10 trainable soft prompt vectors + 3-layer MLP classifier.  
- **Parameters**: 377,475 trainable.  
- **Training**:  
  - Weighted CrossEntropyLoss (class imbalance).  
  - Linear LR scheduler with warmup.  
  - Gradient clipping (max norm=1.0).  
  - Early stopping (patience=3).  
- **Results**:  
  - Accuracy: **70.0%**  
  - Macro F1: **0.649**  
  - Struggled with Neutral class (F1=0.383).  

---

### 🔹 Method 2: Hard Prompting with Gemma-3
- **Approach**: Prompt engineering with `gemma3:4b` decoder-only model.  
- **Strategies Tested**: Zero-Shot, Chain-of-Thought, Few-Shot variations.  
- **Best Prompt**: Simple Zero-Shot direct command.  
- **Results**:  
  - Accuracy: **82.5%**  
  - Macro F1: **0.759**  
  - Negative & Positive F1 near 0.90.  
  - Neutral class improved vs. Soft Prompting, but still challenging (F1=0.498).  

---

## 📊 Results Comparison

| Method                  | Accuracy | Macro F1 | Neg F1 | Neu F1 | Pos F1 |
|--------------------------|----------|----------|--------|--------|--------|
| Soft Prompting (BERT)   | 0.7000   | 0.649    | 0.791  | 0.383  | 0.773  |
| Hard Prompting (Gemma-3)| 0.8252   | 0.759    | 0.897  | 0.498  | 0.883  |

**Conclusion**: Hard Prompting with Gemma-3 clearly outperforms Soft Prompting with BERT, especially in accuracy (+12.5%) and macro F1 (+11%). However, Soft Prompting remains resource-efficient and much faster at inference time.

---

## 📂 Repository Structure
```

├── data/                       # Yelp dataset splits (train.csv, val.csv, test.csv)
├── soft\_prompting/             # BERT soft prompt tuning implementation
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
├── hard\_prompting/             # Prompt engineering with Gemma-3
│   ├── prompts/
│   ├── evaluate.py
├── results/                    # Metrics, confusion matrices, plots
│   ├── soft\_prompt\_confusion.png
│   ├── hard\_prompt\_confusion.png
│   ├── comparison.csv
└── README.md

```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Install dependencies:
```bash
  pip install torch transformers datasets matplotlib
```

### Training Soft Prompting Model

```bash
cd soft_prompting
python train.py --train ../data/train.csv --val ../data/val.csv
python evaluate.py --test ../data/test.csv
```

### Running Hard Prompting

```bash
cd hard_prompting
python evaluate.py --model gemma3:4b --prompt zero_shot
```

---

## ⚙️ Hardware Used

* GPU: NVIDIA GeForce RTX 4060 Ti (16GB VRAM)

---

## 📌 Key Takeaways

* **Hard Prompting** (Gemma-3) excels in raw performance but is resource-heavy.
* **Soft Prompting** (BERT) is efficient, fast, and lightweight but less accurate.
* Both struggle with **Neutral sentiment**, reflecting linguistic ambiguity.

---

## 📜 License

MIT License © 2025 Mohammad Javad Najafi
