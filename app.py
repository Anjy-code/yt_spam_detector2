from flask import *
import joblib
import nltk
import numpy as np

app = Flask(__name__)

nltk.download('punkt')
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")
encoder = joblib.load("model/encoder.pkl")

@app.route("/")
def home():
    return render_template("web.html")

@app.route("/predict",methods=["POST"])
def predict():
    data = request.get_json()
    text = data["message"]
    num_chars = len(text)
    num_words = len(nltk.word_tokenize(text))
    X = vectorizer.transform([text]).toarray()
    vect_X = np.array(X)
    vect_X_0d = np.squeeze(vect_X)
    other_factors = np.array([num_chars, num_words])
    entries = np.concatenate([vect_X_0d,other_factors]).reshape(1,-1)
    prob = model.predict_proba(entries)
    pred = model.predict(entries)
    scam_prob = float(round(prob[0][1],2)*100)
    lbl = encoder.inverse_transform([pred])[0]
    print(scam_prob)
    return jsonify({
        "label":lbl,
        "scam_probability":scam_prob
    })
    

if __name__ == "__main__":
    app.run(debug=True)
