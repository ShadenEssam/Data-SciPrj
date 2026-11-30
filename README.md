# Emotion Detection in Text (NLP)

Classifies short texts into 7 emotions (including joy, sadness and surprise) by comparing classical machine learning and deep learning models on the same dataset.

## What's inside

- `Dataset1EmotionDetectionTeam16.ipynb`: full experiments and model comparison
- `Cleaned_Merged_Emotion_Detection_Models_(2)_(7) (1).ipynb`: cleaned, merged version of the models

## Approach

- **Preprocessing:** cleaning, stopword removal, stemming (NLTK), TF-IDF features
- **Classical ML:** Logistic Regression, Naive Bayes, Linear SVM, KNN, Decision Tree, Random Forest, Gradient Boosting, MLP (with GridSearchCV)
- **Deep learning:** LSTM, BiLSTM, GRU, BiGRU, 1D CNN, CNN-BiLSTM, CNN with attention

## Results

The best deep learning model was the **1D CNN, with about 93% accuracy** on the 3,424-sample test split. Several classical models reached about 83 to 87%. The rare "surprise" class was the hardest for every model.

## Tech stack

Python, scikit-learn, TensorFlow/Keras, NLTK, pandas, Matplotlib, Seaborn

## Run

Open the notebooks in Google Colab or Jupyter and run all cells. The dataset is downloaded with `kagglehub`.

## Author

Shaden Essam, with Team 16
