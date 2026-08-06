import json

from matcher import calcular_match


def response(status_code, body):
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json"
        },
        "body": json.dumps(body, ensure_ascii=False)
    }


def lambda_handler(event, context):

    try:

        body = event.get("body", event)

        if isinstance(body, str):
            body = json.loads(body)

        if not body:
            return response(
                400,
                {"erro": "Body JSON não enviado"}
            )

        cv = body.get("cv")
        vaga = body.get("vaga")

        if not isinstance(cv, str):
            return response(
                400,
                {"erro": "Campo 'cv' inválido"}
            )

        if not isinstance(vaga, str):
            return response(
                400,
                {"erro": "Campo 'vaga' inválido"}
            )

        if not cv.strip():
            return response(
                400,
                {"erro": "Campo 'cv' vazio"}
            )

        if not vaga.strip():
            return response(
                400,
                {"erro": "Campo 'vaga' vazio"}
            )

        result = calcular_match(cv, vaga)


        return response(200, result)

    except Exception as e:

        return response(
            500,
            {
                "erro": str(e)
            }
        )