import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load stopwords
stop_words = set(stopwords.words('english'))

# Create lemmatizer object
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):

    text = text.lower()

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    tokens = word_tokenize(text)

    filtered_tokens = [word for word in tokens if word not in stop_words]

    lemmatized_tokens = [
        lemmatizer.lemmatize(word)
        for word in filtered_tokens
    ]

    # Convert list back to sentence
    final_text = " ".join(lemmatized_tokens)

    return final_text