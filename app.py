from flask import Flask, request, render_template_string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pdfminer.high_level import extract_text as pdf_text
import docx

TPL = """
<h2>Plagiarism Checker</h2>
<form method="post" enctype="multipart/form-data">
  Texto A: <input type="file" name="a"><br><br>
  Texto B: <input type="file" name="b"><br><br>
  <button type="submit">Comparar</button>
</form>
{% if score is not none %}
  <p>Similaridade (0-100%): <b>{{(score*100)|round(2)}}</b></p>
{% endif %}
"""

def read_file(f):
    if not f: return ''
    filename = f.filename.lower()
    data = f.read()
    if filename.endswith('.pdf'):
        return pdf_text(bytes(data))
    elif filename.endswith('.docx'):
        d = docx.Document(io.BytesIO(data))
        return '\n'.join([p.text for p in d.paragraphs])
    else:
        return data.decode('utf-8', errors='ignore')

import io
app = Flask(__name__)

@app.route('/', methods=['GET','POST'])
def index():
    score = None
    if request.method == 'POST':
        a = read_file(request.files.get('a'))
        b = read_file(request.files.get('b'))
        vec = TfidfVectorizer().fit_transform([a,b])
        score = cosine_similarity(vec[0:1], vec[1:2])[0][0]
    return render_template_string(TPL, score=score)

if __name__ == '__main__':
    app.run(debug=True, port=8000)
