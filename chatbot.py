import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = pd.read_csv("faq.csv")

questions = data["Question"]

vectorizer = TfidfVectorizer()

question_vectors = vectorizer.fit_transform(questions)

print("FAQ Chatbot Started")
print("Type 'exit' to stop")

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        print("Chatbot Closed")
        break

    user_vector = vectorizer.transform([user_input])

    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )

    index = similarity.argmax()

    answer = data["Answer"][index]

    print("Bot:", answer)