
```markdown
# 🧠 Mental Health Insights Engine

An AI-powered Streamlit web application that performs psychological risk assessment and classification using Natural Language Processing (NLP). 



The engine uses a Machine Learning pipeline (TF-IDF Vectorization + Logistic Regression) to analyze patient responses and classify them into categories such as Normal, Anxiety, Depression, Stress, Bipolar, and Suicidal.

## 🌟 Features

* **📋 Screening Assessment:** A dynamic questionnaire interface that evaluates patient inputs and generates a clinical risk profile with probability distributions.
* **📂 Batch Processing:** Upload CSV files to instantly classify hundreds of patient records or journal entries at once. Includes downloadable result reports.
* **📊 Engine Telemetry & XAI:** Real-time dashboard showing model accuracy, confusion matrices, and Explainable AI (XAI) feature importance (showing the top trigger words for each psychological condition).

## 📁 Project Structure

```text
mental-health-engine/
├── app.py                  # Main Streamlit application code
├── Combined Data.csv       # Training dataset (Required)
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignore rules
└── README.md               # Project documentation

```

## 🚀 Installation & Setup

**1. Clone the repository**

```bash
git clone [https://github.com/yourusername/mental-health-engine.git](https://github.com/yourusername/mental-health-engine.git)
cd mental-health-engine

```

**2. Create a virtual environment (Recommended)**

```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

```

**3. Install dependencies**

```bash
pip install -r requirements.txt

```

**4. Add your dataset**
Ensure that the `Combined Data.csv` file is placed in the root directory of the project (the same folder as `app.py`).

**5. Run the application**

```bash
streamlit run app.py

```

## 🛠️ Technologies Used

* **Frontend:** [Streamlit](https://streamlit.io/)
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`)
* **Data Visualization:** Plotly Express & Graph Objects

## ⚠️ Disclaimer

This application is for **educational and demonstration purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of a qualified mental health provider with any questions you may have regarding a medical condition.

```

```
