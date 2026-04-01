from flask import Flask, request, jsonify
from ia.matcher import calcular_match

app = Flask(__name__)

@app.route('/match', methods=['POST'])
def match():
    data = request.get_json()
    score = calcular_match(data["cv"], data["vaga"])
    return jsonify({'match_score': score})

if __name__ == '__main__':
    app.run()