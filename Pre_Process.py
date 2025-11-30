import pandas as pd
import re, string, nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split

# --- setup ---
nltk.download('stopwords')
nltk.download('wordnet')

# 1️⃣ Load dataset
df = pd.read_csv("balanced_final_lung_dataset.csv")
print("Loaded rows:", len(df))

# 2️⃣ Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\d+", " ", text)                       # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    words = text.split()
    stop_words = set(stopwords.words('english'))
    words = [w for w in words if w not in stop_words]       # remove stop-words
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(w) for w in words]        # lemmatize
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)
df["label"] = df["label"].astype(int)

# 3️⃣ Train / validation / test split
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df["label"])

print(f"Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")

# 4️⃣ Save files for models
train_df.to_csv("train_data.csv", index=False)
val_df.to_csv("val_data.csv", index=False)
test_df.to_csv("test_data.csv", index=False)

print("Saved: train_data.csv, val_data.csv, test_data.csv")
