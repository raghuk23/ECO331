# Investor Emotions and Intraday Stock Returns

This project studies how **pre-market investor emotions**, extracted from social-media text using a **Transformer-based NLP model**, affect **same-day intraday stock returns**.

The workflow integrates **machine learning–derived emotion probabilities** with **panel econometric models**, preserving causal timing and interpretability.

---

## 🔍 Research Question

Do investor emotions expressed before market open predict same-day open-to-close stock returns?

---

## 🧠 Methodology

### Emotion Extraction (Machine Learning)
- Applied a **pretrained Transformer (BERT-style sequence classifier)** to StockTwits messages
- Generated **7-class emotion probability vectors** (anger, fear, joy, etc.)
- Aggregated message-level predictions to **firm-day emotion signals** using pre-market filtering

### Financial Modeling (Econometrics)
- Used firm-day **intraday open-to-close returns**
- Estimated **firm and date fixed-effects panel regressions**
- Clustered standard errors at the firm level
- Included standard financial controls (momentum, reversal, volatility)

---

## 📊 Key Results

- **Joy** predicts positive intraday returns (+2.7 bps)
- **Fear** and **anger** predict negative intraday returns (−3.3 bps, −2.2 bps)
- Transformer-based probability vectors improve statistical power, increasing absolute **t-statistics by ~15–30%** relative to single-score sentiment baselines

---

## 📁 Repository Structure

- `src/` — NLP and econometric pipeline
- `data/` — Aggregated firm-day emotion and return data
- `results/` — Regression outputs and tables

---

## ⚙️ How to Run

```bash
pip install -r requirements.txt
python src/step5_econometrics.py
