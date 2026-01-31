from flask import Flask,render_template,request
import nltk
from nltk.corpus import stopwords
from string import punctuation
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import pickle

tfidf=pickle.load(open('tfidf.pkl','rb'))
model=pickle.load(open('model.pkl','rb'))




ps=PorterStemmer()




app=Flask(__name__)


def transform_text(text):
    text=text.lower()
    text=word_tokenize(text)
    y=[]
    for i in text:
        if i.isalnum():
            y.append(i)
    text=y[:]
    y.clear()
    lst=stopwords.words('english')+list(punctuation)
    for i in text:
        if i not in lst:
            y.append(i)
    text=y[:]
    y.clear()
    for i in text:
        y.append(ps.stem(i))
    return " ".join(y)
    


@app.route("/",methods=["GET","POST"])
def main():
    Result=None
    if request.method=="POST":
        input_text=request.form["text_input"]
        transformed_text=transform_text(input_text)
        vectorized_text=tfidf.transform([transformed_text]).toarray()
        pred=model.predict(vectorized_text)
        if pred[0]==1:
            Result="Fake"
        else :
            Result="True"


    return render_template("base.html",Result=Result)



if __name__=="__main__":
    app.run(debug=True)