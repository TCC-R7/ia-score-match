from flask import Flask, request, jsonify

app = Flask(__name__)


# ============================================================
# CORS
# ============================================================

@app.after_request
def after_request(response):

    origin = request.headers.get("Origin")

    allowed_origins = {
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    }

    if origin in allowed_origins:

        response.headers["Access-Control-Allow-Origin"] = origin

        response.headers["Access-Control-Allow-Methods"] = (
            "GET, POST, OPTIONS"
        )

        response.headers["Access-Control-Allow-Headers"] = (
            "Content-Type, Authorization"
        )

    return response


# ============================================================
# MATCH
# ============================================================

def _validar_item(item, tipo):

    if not isinstance(item, dict):
        return f"Cada item de '{tipo}' deve ser um objeto"

    if not isinstance(item.get("nome"), str) or not item["nome"].strip():
        return f"Cada item de '{tipo}' deve ter um campo 'nome' não vazio"

    if not isinstance(item.get("texto"), str) or not item["texto"].strip():
        return f"Cada item de '{tipo}' deve ter um campo 'texto' não vazio"

    return None


def _calcular_analises(data):

    curriculos = data.get("curriculos")
    vagas = data.get("vagas")

    if not isinstance(curriculos, list) or not curriculos:
        return None, "O campo 'curriculos' deve ser uma lista não vazia"

    if not isinstance(vagas, list) or not vagas:
        return None, "O campo 'vagas' deve ser uma lista não vazia"

    for tipo, itens in (("curriculos", curriculos), ("vagas", vagas)):
        for item in itens:
            erro = _validar_item(item, tipo)
            if erro:
                return None, erro

    from ia.matcher import calcular_match

    analises = []

    for vaga in vagas:
        for curriculo in curriculos:
            resultado = calcular_match(
                curriculo["texto"],
                vaga["texto"]
            )

            analises.append({
                "nome_curriculo": curriculo["nome"],
                "nome_vaga": vaga["nome"],
                "resultado": resultado
            })

    return {
        "quantidade_analises": len(analises),
        "analises": analises
    }, None

@app.route("/match", methods=["POST", "OPTIONS"])
def match():

    # --------------------------------------------------------
    # PREFLIGHT CORS
    # --------------------------------------------------------

    if request.method == "OPTIONS":
        return "", 204

    # --------------------------------------------------------
    # JSON
    # --------------------------------------------------------

    data = request.get_json(silent=True)

    if not data:

        return jsonify({
            "erro": "O corpo da requisição deve conter JSON"
        }), 400

    # --------------------------------------------------------
    # DADOS
    # --------------------------------------------------------

    if "curriculos" in data or "vagas" in data:

        try:
            resultado, erro = _calcular_analises(data)

            if erro:
                return jsonify({"erro": erro}), 400

            return jsonify(resultado)

        except Exception as e:
            return jsonify({
                "erro": "Erro ao calcular o match",
                "tipo": type(e).__name__,
                "mensagem": str(e)
            }), 500

    cv = data.get("cv")
    vaga = data.get("vaga")

    # --------------------------------------------------------
    # VALIDAÇÃO
    # --------------------------------------------------------

    if not isinstance(cv, str) or not isinstance(vaga, str):

        return jsonify({
            "erro": "Os campos 'cv' e 'vaga' devem ser strings"
        }), 400

    if not cv.strip() or not vaga.strip():

        return jsonify({
            "erro": "Os campos 'cv' e 'vaga' não podem estar vazios"
        }), 400

    # --------------------------------------------------------
    # CALCULAR MATCH
    # --------------------------------------------------------

    try:

        from ia.matcher import calcular_match

        resultado = calcular_match(
            cv,
            vaga
        )

        resultado["nome_curriculo"] = data.get(
            "nome_curriculo",
            "Currículo sem nome"
        )

        resultado["nome_vaga"] = data.get(
            "nome_vaga",
            "Vaga sem nome"
        )

        return jsonify(resultado)

    except Exception as e:

        print()
        print("=" * 80)
        print("ERRO AO CALCULAR MATCH")
        print("=" * 80)

        print(
            f"Tipo: {type(e).__name__}"
        )

        print(
            f"Mensagem: {e}"
        )

        print("=" * 80)

        return jsonify({
            "erro": "Erro ao calcular o match",
            "tipo": type(e).__name__,
            "mensagem": str(e)
        }), 500


# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5050,
        debug=True )