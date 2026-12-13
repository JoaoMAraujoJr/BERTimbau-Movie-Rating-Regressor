![PotiCRITIC](https://i.imgur.com/XtlMMzy.png)

# PotiCRITIC — Regressor de Notas de Filmes em Português

Projeto final da disciplina de **Aprendizado Profundo (2026.2)**.

## Problema
Dado o texto de uma resenha de filme em português brasileiro, prever a **nota numérica contínua de 1 a 5 estrelas** por meio de modelos de regressão baseados em Deep Learning e Processamento de Linguagem Natural (PLN).

## Dataset
Utilizamos o **UTLC-Movies** (parte do *UTLCorpus*), composto por **1.487.449 avaliações reais de filmes em português brasileiro** coletadas da rede social Filmow, com notas de 1 a 5 estrelas e 10 partições estratificadas oficiais (`kfold_rating`).

- **Fonte:** [UTLC-Movies — Kaggle](https://www.kaggle.com/datasets/fredericods/ptbr-sentiment-analysis-datasets?select=utlc_movies.csv)
- **Pré-processamento:** uso do texto original (`review_text`, preservando acentos, pontuação e capitalização), remoção de nulos, duplicatas e resenhas com menos de 20 caracteres, e normalização *z-score* do alvo calculada exclusivamente sobre o conjunto de treino.
- **Divisão fixa (respeitando `kfold_rating`):** folds 1–8 para treino (`32.000` amostras estratificadas), fold 9 para validação (`4.000`) e fold 10 para teste (`4.000`).

## Modelos Comparados
Todos os modelos são treinados e avaliados sobre **exatamente o mesmo conjunto de teste** em [`jupyters/Regressor.ipynb`](jupyters/Regressor.ipynb):

| Modelo | Abordagem | Loss | MAE | RMSE | R² |
| --- | --- | --- | :---: | :---: | :---: |
| Baseline (média) | Referência trivial | — | *preencher após Colab* | *preencher após Colab* | *preencher após Colab* |
| **BiLSTM (do zero)** | Baseline neural recorrente | MSE | *preencher após Colab* | *preencher após Colab* | *preencher após Colab* |
| **BERTimbau (MSE)** | Fine-tuning (`bert-base-portuguese-cased`) | MSE | *preencher após Colab* | *preencher após Colab* | *preencher após Colab* |
| **BERTimbau (Huber)** | Fine-tuning (`bert-base-portuguese-cased`) | Huber | *preencher após Colab* | *preencher após Colab* | *preencher após Colab* |

> **Modelo final:** selecionado automaticamente pelo menor RMSE no teste (com análise de erros e casos de falha documentados no notebook).

## Pesos do Modelo e Slides
Arquivos grandes não são versionados no GitHub:
- **Pesos treinados (`regressor.pt`):** *(colar aqui o link público do Google Drive após o treino corrigido)*
- **Slides da apresentação (PDF):** *(adicionar o PDF no repositório em `slides/` antes da entrega)*

## Como Executar

### 1. Notebook completo no Google Colab (Treino + Comparação + Interface)
1. Abra [`jupyters/Regressor.ipynb`](jupyters/Regressor.ipynb) no **Google Colab** com GPU habilitada (`Ambiente de execução → Alterar tipo → T4 GPU`).
2. Execute as células em ordem — o notebook baixa o dataset automaticamente via `kagglehub` (ou lê do Google Drive se montado), treina e compara os 3 modelos, gera a análise de erros, salva `regressor.pt` e sobe a interface Gradio ao final.

### 2. Interface Gradio standalone (`app.py`)
No **Google Colab** (usando um `regressor.pt` já salvo, sem retreinar):

```bash
git clone https://github.com/JoaoMAraujoJr/BERTimbau-Movie-Rating-Regressor.git
cd BERTimbau-Movie-Rating-Regressor
pip install -q -r requirements.txt
python app.py --weights "/content/drive/MyDrive/PROJETO FINAL/pesos/regressor.pt" --share
```

Ou **localmente em ambiente virtual (`.venv`)** no Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

## Estrutura do Repositório
- `jupyters/Regressor.ipynb` — relatório técnico executável (EDA, pré-processamento, 3 modelos, comparação, análise de falhas e interface).
- `app.py` — interface interativa em Gradio (review → nota numérica + 5 estrelas proporcionais).
- `requirements.txt` — dependências Python.
- `saved_model/` — arquivos leves do tokenizador do BERTimbau.
