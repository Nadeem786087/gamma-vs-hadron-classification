# Gamma vs Hadron Particle Classification

This project uses **Machine Learning** and **Deep Learning** models to classify cosmic particle events as **gamma** or **hadron** based on data from the **UCI Machine Learning Repository**.

---

## 📂 Dataset
**Source:**  
Dua, D. and Graff, C. (2019). UCI Machine Learning Repository  
[http://archive.ics.uci.edu/ml](http://archive.ics.uci.edu/ml)  
Donated by: P. Savicky, Institute of Computer Science, AS of CR, Czech Republic.  

**File Used:** `magic04.data`

**Columns:**
- `fLength`  
- `fWidth`  
- `fSize`  
- `fConc`  
- `fConc1`  
- `fAsym`  
- `fM3Long`  
- `fM3Trans`  
- `fAlpha`  
- `fDist`  
- `class` (Target: gamma=1, hadron=0)

---

##  Steps Performed

### 1. Data Loading & Preprocessing
- Loaded dataset using **pandas**.
- Added column names.
- Cleaned `class` column:
  - Stripped spaces, converted to lowercase.
  - Encoded `g` → `1` (gamma) and `h` → `0` (hadron).

### 2. Data Visualization
- Created **histograms** for each feature showing distribution for gamma vs hadron particles.

### 3. Data Splitting
- Randomly split dataset into:
  - **60%** Training
  - **20%** Validation
  - **20%** Testing

### 4. Feature Scaling & Balancing
- Standardized features using `StandardScaler`.
- Used **RandomOverSampler** for balancing classes in the training set.

---

##  Machine Learning Models
Trained and evaluated multiple traditional ML models:
- **K-Nearest Neighbors (KNN)** → k=1
- **Naive Bayes** (GaussianNB)
- **Logistic Regression**
- **Support Vector Machine (SVM)**

**Metrics used:** `classification_report` (Precision, Recall, F1-score, Accuracy).

---

##  Deep Learning Model
Built and tuned a **Neural Network** using **TensorFlow/Keras**:
- Architecture:
  - Dense layer → ReLU activation
  - Dropout
  - Dense layer → ReLU activation
  - Dropout
  - Output layer → Sigmoid activation
- Loss: **Binary Crossentropy**
- Optimizer: **Adam** (learning rates tested: 0.01, 0.005, 0.001)
- Hyperparameters tuned:
  - Number of nodes per layer: 16, 32, 64
  - Dropout probability: 0, 0.2
  - Batch sizes: 32, 64, 128
  - Epochs: 100
- Selected the best model based on **lowest validation loss**.

---

## 📊 Results
| Model                | Accuracy (approx.) |
|----------------------|--------------------|
| KNN (k=1)            | ~85%               |
| Naive Bayes          | ~80%               |
| Logistic Regression  | ~83%               |
| **SVM**              | **87%** ✅         |
| **Neural Network**   | ~86%               |

### Neural Network Conclusion:
- Balanced performance between gamma and hadron classes.
- Precision & recall both high (~85–86%).
- Good generalization — no major overfitting observed.
- Performs close to the SVM baseline, with potential for improvement by increasing model depth or experimenting with regularization.

---

## 📦 Requirements
```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn tensorflow
