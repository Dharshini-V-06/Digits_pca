#  Handwritten Digits Classification using PCA and ML Models

##  Project Overview

This project applies **Principal Component Analysis (PCA)** for dimensionality reduction and compares multiple **machine learning models** (Logistic Regression, K-Nearest Neighbors, Random Forest, and Support Vector Machine) to classify handwritten digits.
The dataset used is the **Digits dataset** from the **UCI Machine Learning Repository**.

---

##  Dataset Details

**Dataset Source:** [UCI ML Repository - Digits Dataset (ID: 80)](https://archive.ics.uci.edu/)
**Features:** 64 pixel intensity values (8×8 image flattened)
**Samples:** 5,620
**Target:** Digit labels (0–9)

---

##  Project Workflow

###  Import Libraries

Used Python libraries:
`numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, and `ucimlrepo`.

###  Load Dataset

Fetched the **Digits dataset** using `fetch_ucirepo(id=80)` and extracted features (`X`) and labels (`y`).
Checked for missing or duplicate values — none found.

###  Data Preprocessing

* Standardized the features using **StandardScaler**.
* Applied **PCA** to reduce dimensionality while preserving 95% variance.

  * Found that **42 principal components** explain 95% of the total variance.

###  Train-Test Split

Split data into **80% training** and **20% testing** using `train_test_split` with stratification.

###  Model Training

Trained four models:

* Logistic Regression
* K-Nearest Neighbors (KNN)
* Random Forest Classifier
* Support Vector Machine (SVM with RBF kernel)

###  Model Evaluation

Each model was evaluated using **Accuracy**, **Precision**, **Recall**, and **F1-score**.

---

## Model Performance

| Model                | Accuracy   | Precision  | Recall     | F1-score   |
| -------------------- | ---------- | ---------- | ---------- | ---------- |
| Logistic Regression  | 0.9671     | 0.9673     | 0.9670     | 0.9671     |
| KNN                  | 0.9786     | 0.9787     | 0.9786     | 0.9786     |
| Random Forest        | 0.9671     | 0.9675     | 0.9670     | 0.9671     |
| **SVM (Best Model)** | **0.9893** | **0.9894** | **0.9893** | **0.9893** |

 **Best Performing Model:** SVM with RBF Kernel (`C=10`, `gamma=0.01`)

---

##  Final Model

```python
best_model = SVC(kernel='rbf', gamma=0.01, C=10, probability=True, random_state=42)
best_model.fit(X_train, y_train)
```

**Final Evaluation Metrics:**

```
Accuracy: 0.9893
Precision: 0.9894
Recall: 0.9893
F1 Score: 0.9893
```

---

## 📊 Visualization

A **PCA Cumulative Explained Variance** graph shows how the number of components contributes to total variance.

* The red line indicates **95% variance**.
* The green line marks **42 components** selected for dimensionality reduction.

---

## 💡 Key Insights

* PCA successfully reduced features from **64 → 42**, retaining 95% variance.
* **SVM outperformed all other models**, achieving nearly **99% accuracy**.
* Logistic Regression and Random Forest performed similarly, but below SVM and KNN.

---

## 🧰 Technologies Used

* **Python 3.10+**
* **Libraries:**

  * `numpy`, `pandas`
  * `matplotlib`, `seaborn`
  * `scikit-learn`
  * `ucimlrepo`

---

## 🚀 Future Improvements

* Tune SVM hyperparameters using **GridSearchCV** for potential performance boost.
* Try **Deep Learning (CNNs)** for higher accuracy and image-level feature extraction.
* Perform **cross-validation** for more robust evaluation.

---

## 📂 Project Structure

```
📦 Digits_Classification_PCA
 ┣ 📜 digits_classification.ipynb
 ┣ 📜 README.md
 ┗ 📂 results/
     ┗ 📊 model_performance.csv
```



Would you like me to make this into a properly formatted **Markdown file (`README.md`)** you can directly save in your project folder?
