FROM public.ecr.aws/lambda/python:3.11

ENV HF_HOME=/var/task/huggingface
ENV TRANSFORMERS_CACHE=/var/task/huggingface
ENV SENTENCE_TRANSFORMERS_HOME=/var/task/huggingface

COPY requirements.txt .

RUN pip install --upgrade pip

RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /var/task/model

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', cache_folder='/var/task/model')"

COPY . .

CMD ["app.lambda_handler"]