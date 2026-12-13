# Machine Learning Project

A Machine Learning project covering three different data types: numerical, image, and text data. Each part explores data preprocessing, model training, evaluation, and prediction.

The project also includes a Streamlit GUI that allows users to interact with the trained models.

## Project Structure

```text
ML-Project/
│
├── part_a_numerical/
├── part_b_images/
├── part_c_text/
├── gui/
├── models/
│   ├── numerical/
│   ├── images/
│   └── text/
│
├── README.md
└── requirements.txt
```

## Project Parts

### Part A: Used Car Price Prediction

**Type:** Numerical Data – Regression

Predicting used car prices based on available vehicle features.

**Models implemented:**
- Linear Regression
- K-Nearest Neighbors Regressor
- Voting Ensemble
- Linear Regression from Scratch (NumPy)

**Dataset:** [Used Car Price Prediction – Kaggle](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset
)

**Notebook:** `part_a_numerical/Regression.ipynb`

### Part B: Flowers Recognition

**Type:** Image Data – Classification and Clustering

Classifying flower images into different categories using image preprocessing and feature extraction.

**Models implemented:**
- Logistic Regression
- K-Nearest Neighbors Classifier
- K-Means Clustering

**Dataset:** [Flowers Recognition – Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)

**Notebook:** `part_b_images/Image Classification.ipynb`

**Dataset Organization:**

The dataset should be placed inside `part_b_images/flowers_resized_320x240/`, organized into class folders.

### Part C: SMS Spam Detection

**Type:** Text Data – Classification

Classifying SMS messages as either Spam or Ham (legitimate messages) using Natural Language Processing techniques.

**Models implemented:**
- Logistic Regression
- Linear Support Vector Machine (Linear SVM)

**Dataset:** [SMS Spam Collection – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

**Notebook:** `part_c_text/Text Classification.ipynb`

## Installation

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd ML-Project
```

2. Create and activate a virtual environment (recommended):

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Notebooks

Launch Jupyter Notebook or JupyterLab:

```bash
jupyter lab
```

Open and execute the notebooks in their respective folders:

1. `part_a_numerical/Regression.ipynb`
2. `part_b_images/Image Classification.ipynb`
3. `part_c_text/Text Classification.ipynb`

Make sure the required datasets are downloaded and placed in the expected directories before running the notebooks.

## Running the GUI

After installing the requirements and ensuring the trained model files are available inside the `models/` directory, run:

```bash
python -m streamlit run gui/app.py
```

The application will open in your default browser.

## Saved Models

The `models/` directory contains the trained models and preprocessing objects required by the GUI.

- `models/numerical/`: Regression models and numerical preprocessing objects.
- `models/images/`: Image classification models and image preprocessing objects.
- `models/text/`: Text classification models and TF-IDF vectorizers.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Pillow
- Joblib
- Streamlit
- Jupyter Notebook

## Notes

- Some saved model files, particularly `pca_100.joblib` and `pca_300.joblib`, exceed GitHub's 100 MB file size limit and are therefore not included in this repository.
- These files are generated during the training process in Part B.
- To use the GUI with these models, run the corresponding notebook to regenerate the required files and place them in the appropriate directory under `Models/`.
- Large datasets are also excluded from the repository. Download links are provided in their respective project sections.
- All other required dependencies are listed in `requirements.txt`.