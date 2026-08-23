from flask import Flask, request, jsonify

app = Flask(__name__)

@app.after_request
def after_request(response):
    origin = request.headers.get('Origin')
    allowed_origins = {'http://localhost:5173', 'http://127.0.0.1:5173'}

    if origin in allowed_origins:
        response.headers['Access-Control-Allow-Origin'] = origin
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'

    return response

@app.route('/match', methods=['POST', 'OPTIONS'])
def match():
    if request.method == 'OPTIONS':
        return '', 204
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"erro": "O corpo da requisição deve conter JSON"}), 400

    cv = data.get("cv")
    vaga = data.get("vaga")

    if not isinstance(cv, str) or not isinstance(vaga, str):
        return jsonify({"erro": "Os campos 'cv' e 'vaga' devem ser strings"}), 400
    if not cv.strip() or not vaga.strip():
        return jsonify({"erro": "Os campos 'cv' e 'vaga' não podem estar vazios"}), 400

    from ia.matcher import calcular_match

    result = calcular_match(cv, vaga)
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5050, debug=True)
