# Aspect-Based Sentiment Classification for Airline Reviews

**Notebooks:**  
- `data_scrape_reviews.ipynb` → Data collection & aspect sentiment labeling  
- `ml_model_with_bert_embeddings.ipynb` → Embedding generation & ML modeling  

---

## 📌 Overview
This project implements **Aspect-Based Sentiment Analysis (ABSA)** on airline passenger reviews.  
The goal is to classify **sentiment polarity (Positive / Negative / Neutral)** for each major service aspect:

- Flight Experience (delays, boarding, punctuality)  
- Seat  
- Food  
- Baggage  
- Crew  
- Check-In  

By analyzing reviews at this granular level, the project supports **data-driven insights** into customer satisfaction drivers.  

---

## 📊 Dataset

- **Source:** Scraped ~1500 reviews from [AirlineQuality.com](https://www.airlinequality.com/airline-reviews/air-india/) using Selenium.  
- **Format:** CSV file (`airline_reviews.csv`) with raw review texts.  
- **Labeling:**  
  - Automated aspect & sentiment tagging using **OpenAI GPT API**.  
  - Saved as `tagged_airline_reviews_full.csv`.  
  - Each review mapped to multiple aspects with polarity labels.  

---

## 🛠️ Tools & Technologies

- **Languages:** Python (Jupyter/Colab)  
- **Web Scraping:** Selenium, webdriver-manager  
- **Data Processing:** pandas, numpy, regex  
- **Aspect Labeling:** OpenAI GPT (`gpt-4o-mini`)  
- **Embeddings:** BERT (`bert-base-uncased`, HuggingFace Transformers)  
- **ML Models:**  
  - Random Forest (sklearn)  
  - XGBoost (multi-class classification)  
- **Visualization:** matplotlib  

---

## ⚙️ Project Workflow

1. **Data Collection**
   - Scraped 150+ pages of reviews from [AirlineQuality](https://www.airlinequality.com/) using Selenium.
   - Expanded "read more" sections for full review texts.
   - Stored in `airline_reviews.csv`.

2. **Aspect-Sentiment Tagging**
   - Used **OpenAI GPT-4o-mini** to assign aspect-wise sentiments.
   - JSON-format labels per review → `tagged_airline_reviews_full.csv`.

3. **Preprocessing**
   - Cleaned text (remove line breaks, extra spaces).
   - Expanded aspect-sentiment dict into structured columns.

4. **Embedding with BERT**
   - Generated 768-dim embeddings using `bert-base-uncased`.
   - Each review mapped to a dense vector representation.

5. **Model Training**
   - **Random Forest**: per-aspect baseline model.
   - **XGBoost**: tuned hyperparameters with GridSearchCV.
   - Multi-class classification: Negative (-1), Neutral (0), Positive (1).

6. **Evaluation**
   - Accuracy, Precision, Recall, F1-score.
   - Confusion Matrices per aspect.

---

## 📊 Results (XGBoost)

| Aspect            | CV F1 Macro | Test Accuracy | Notes |
|-------------------|-------------|---------------|-------|
| Flight Experience | 52.49%      | **89.90%**    | Strong accuracy, weaker macro-F1 due to imbalance |
| Seat              | 65.05%      | 67.17%        | Balanced performance |
| Food              | 62.83%      | 69.19%        | Performs well on Positive reviews |
| Baggage           | 44.02%      | 71.72%        | Model struggles with Neutral/Negative |
| Crew              | 58.00%      | 80.30%        | Excellent recall for Positive sentiment |
| Check-In          | 57.48%      | 67.68%        | Decent but Neutral class weak |

---

## 📊 Results (Random Forest)

| Aspect            | Best Model | Accuracy | Macro F1 |
|-------------------|------------|----------|----------|
| Flight Experience | RF         | 84.5%    | 0.81     |
| Seat              | RF         | 83.2%    | 0.80     |
| Food              | RF         | 80.7%    | 0.77     |
| Crew              | RF         | 86.4%    | 0.83     |
| Baggage           | RF         | 78.9%    | 0.75     |
| Check-In          | RF         | 82.1%    | 0.78     |


📊 Strongest dissatisfaction signals: *delays, baggage handling, seat comfort*.  

---

## ▶️ How to Run

### Option 1: End-to-End Pipeline
Run notebooks in order:
1. `data_scrape_reviews.ipynb`  
   - Scrapes reviews & labels them with OpenAI GPT  
   - Outputs: `tagged_airline_reviews_full.csv`  
2. `ml_model_with_bert_embeddings.ipynb`  
   - Generates embeddings & trains models  
   - Outputs: trained models & evaluation reports  

### Option 2: Pre-Labeled Dataset
- Skip scraping & labeling.  
- Use `tagged_airline_reviews_full.csv` directly.  

---

## 🎯 Learning Outcomes
- Built a **web scraping → NLP labeling → ML modeling** pipeline.  
- **Imbalanced Data Challenge**: Some aspects (e.g., Neutral Crew reviews) are underrepresented, leading to lower F1.  
- **BERT Embeddings**: Provided strong semantic signals, improving classification compared to TF-IDF.  
- **XGBoost > Random Forest**: XGBoost achieved higher accuracy across most aspects.  

---

## 🚀 Future Work
- Balance dataset via **SMOTE / data augmentation**.  
- Use **transformer-based fine-tuned models (BERT, RoBERTa)** instead of embeddings + classical ML.  
- Extend to multiple airlines for **comparative dashboards in Tableau/Power BI**. 

