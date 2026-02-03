import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

print("="*60)
print("EMAIL SPAM CLASSIFIER")
print("="*60)

# Download required NLTK data
print("\nDownloading NLTK data...")
try:
    nltk.download('stopwords', quiet=True)
    print("NLTK data downloaded successfully!")
except:
    print("Note: NLTK data download failed, but continuing...")

# ==================== STEP 1: LOAD DATA ====================
print("\n" + "="*60)
print("STEP 1: Loading Dataset")
print("="*60)

# Download dataset directly from a reliable source
print("\nDownloading SMS Spam Collection dataset...")
url = "https://raw.githubusercontent.com/mohitgupta-omg/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"

try:
    df = pd.read_csv(url, encoding='latin-1')
    print("Dataset downloaded successfully!")
except Exception as e:
    print(f"Error downloading dataset: {e}")
    print("\nPlease download the dataset manually from:")
    print("https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
    exit()

# Remove unnamed columns
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

print(f"\nOriginal columns: {df.columns.tolist()}")
print(f"Dataset shape: {df.shape}")

# Use first two columns (label and message)
first_col = df.columns[0]
second_col = df.columns[1]

df = df[[first_col, second_col]]
df.columns = ['label', 'message']

# Clean data
df = df.dropna()
df = df.drop_duplicates()

print(f"\nCleaned dataset shape: {df.shape}")
print(f"\nLabel distribution:\n{df['label'].value_counts()}")
print(f"\nSample messages:")
for i in range(3):
    print(f"\n{i+1}. Label: {df['label'].iloc[i]}")
    print(f"   Message: {df['message'].iloc[i][:100]}...")

# ==================== STEP 2: PREPROCESSING ====================
print("\n" + "="*60)
print("STEP 2: Text Preprocessing")
print("="*60)

# Initialize stemmer
ps = PorterStemmer()

def preprocess_text(text):
    """
    Preprocess text for model training
    """
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove special characters and numbers
    text = re.sub('[^a-zA-Z]', ' ', text)
    
    # Tokenize
    words = text.split()
    
    # Remove stopwords and apply stemming
    try:
        stop_words = set(stopwords.words('english'))
        words = [ps.stem(word) for word in words if len(word) > 2 and word not in stop_words]
    except:
        words = [ps.stem(word) for word in words if len(word) > 2]
    
    return ' '.join(words)

# Apply preprocessing
print("Preprocessing messages...")
df['processed_message'] = df['message'].apply(preprocess_text)

print(f"\nPreprocessing complete!")
print("\nOriginal vs Processed examples:")
for i in range(3):
    print(f"\n{i+1}. Original: {df['message'].iloc[i][:80]}...")
    print(f"   Processed: {df['processed_message'].iloc[i][:80]}...")

# ==================== STEP 3: FEATURE EXTRACTION ====================
print("\n" + "="*60)
print("STEP 3: Feature Extraction (TF-IDF)")
print("="*60)

# Convert text to numerical features
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(df['processed_message']).toarray()

# Labels
y = df['label'].map({'spam': 1, 'ham': 0})

print(f"\nFeature matrix shape: {X.shape}")
print(f"Number of features: {X.shape[1]}")
print(f"Number of samples: {X.shape[0]}")
print(f"Spam samples: {y.sum()}")
print(f"Ham samples: {len(y) - y.sum()}")

# ==================== STEP 4: TRAIN-TEST SPLIT ====================
print("\n" + "="*60)
print("STEP 4: Splitting Data")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"Training spam ratio: {y_train.sum() / len(y_train) * 100:.2f}%")
print(f"Test spam ratio: {y_test.sum() / len(y_test) * 100:.2f}%")

# ==================== STEP 5: TRAIN MODEL ====================
print("\n" + "="*60)
print("STEP 5: Training Naive Bayes Model")
print("="*60)

model = MultinomialNB()
print("Training model...")
model.fit(X_train, y_train)
print("Model trained successfully!")

# ==================== STEP 6: EVALUATE MODEL ====================
print("\n" + "="*60)
print("STEP 6: Model Evaluation")
print("="*60)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n✓ Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print(f"\nTrue Ham: {cm[0][0]} | False Spam: {cm[0][1]}")
print(f"False Ham: {cm[1][0]} | True Spam: {cm[1][1]}")

# ==================== STEP 7: TEST WITH CUSTOM MESSAGES ====================
print("\n" + "="*60)
print("STEP 7: Testing with Custom Messages")
print("="*60)

def predict_spam(message):
    processed = preprocess_text(message)
    vectorized = vectorizer.transform([processed]).toarray()
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]
    result = "SPAM" if prediction == 1 else "HAM"
    confidence = probability[prediction] * 100
    return result, confidence

test_messages = [
    "Congratulations! You've won a $1000 gift card. Click here now!",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT: Your account will be closed. Verify now!",
    "Can you send me the project report by EOD?",
    "FREE! Call now to claim your prize!!!",
    "Hi mom, I'll be home late today.",
    "You have been selected for a special offer. Reply YES.",
    "Meeting rescheduled to 3 PM."
]

for i, msg in enumerate(test_messages, 1):
    result, confidence = predict_spam(msg)
    print(f"\n[Test {i}] {result} ({confidence:.1f}%)")
    print(f"Message: {msg}")

# ==================== STEP 8: INTERACTIVE TESTING ====================
print("\n" + "="*60)
print("STEP 8: Interactive Testing")
print("="*60)
print("\nTest your own messages! (Type 'quit' to exit)\n")

while True:
    user_message = input("Enter message: ")
    
    if user_message.lower() == 'quit':
        break
    
    if user_message.strip():
        result, confidence = predict_spam(user_message)
        print(f"→ {result} (Confidence: {confidence:.1f}%)\n")

# ==================== SUMMARY ====================
print("\n" + "="*60)
print("PROJECT SUMMARY")
print("="*60)
print(f"\n✓ Dataset: {len(df)} messages")
print(f"✓ Features: {X.shape[1]}")
print(f"✓ Accuracy: {accuracy * 100:.2f}%")
print(f"✓ Algorithm: Multinomial Naive Bayes")
print(f"✓ Vectorization: TF-IDF")
print("\n" + "="*60)