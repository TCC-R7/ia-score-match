from flask import Flask, request, jsonify
from ia.matcher import calcular_match

app = Flask(__name__)

@app.route('/match', methods=['POST'])
def match():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"erro": "O corpo da requisição deve conter JSON"}), 400

    cv = data.get("cv")
    vaga = data.get("vaga")

    if not isinstance(cv, str) or not isinstance(vaga, str):
        return jsonify({"erro": "Os campos 'cv' e 'vaga' devem ser strings"}), 400
    if not cv.strip() or not vaga.strip():
        return jsonify({"erro": "Os campos 'cv' e 'vaga' não podem estar vazios"}), 400

    result = calcular_match(cv, vaga)
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
