

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string

nltk.download('punkt')
nltk.download('stopwords')


faqs = {
    "What is Python?": "Python is a high-level, interpreted programming language used for general-purpose programming.",
    "How to install Python?": "You can install Python from the official website python.org or use Anaconda.",
    "What is NLP?": "NLP stands for Natural Language Processing, a field of AI that deals with text and speech.",
    "What is a chatbot?": "A chatbot is a software application designed to simulate conversation with users.",
    "Who developed Python?": "Python was created by Guido van Rossum and first released in 1991."
}

faq_questions = list(faqs.keys())
faq_answers = list(faqs.values())

def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t not in stopwords.words('english') and t not in string.punctuation]
    return " ".join(tokens)

preprocessed_questions = [preprocess(q) for q in faq_questions]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(preprocessed_questions)
def get_answer(user_query):
    query = preprocess(user_query)
    query_vec = vectorizer.transform([query])
    similarity = cosine_similarity(query_vec, X)
    index = similarity.argmax()
    score = similarity[0][index]
    if score < 0.3:  # Threshold to avoid irrelevant answers
        return "Sorry, I don't know the answer to that."
    return faq_answers[index]
print("🤖 Chatbot is ready! Type 'exit' to quit.\n")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit", "bye"]:
        print("🤖 Chatbot: Goodbye!")
        break
    response = get_answer(user_input)
    print("🤖 Chatbot:", response)
