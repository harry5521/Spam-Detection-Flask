from flask import Flask, render_template, request
import pickle
from preprocess import preprocess_text

app = Flask(__name__)

with open('model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('vectorizer.pkl', 'rb') as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)


@app.route('/')
def home():

    return render_template(
        'index.html'
    )


@app.route('/predict', methods=['POST'])
def predict():

    message = request.form['message']

    processed_message = preprocess_text(
        message
    )

    message_vector = vectorizer.transform(
        [processed_message]
    )

    prediction = model.predict(
        message_vector
    )[0].lower()

    return render_template(
        'index.html',
        prediction=prediction,
        message=message
    )


if __name__ == '__main__':

    app.run(
        debug=True
    )