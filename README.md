![PotiCRITIC](https://i.imgur.com/XtlMMzy.png)

# PotiCRITIC — Regressor de Notas de Filmes em Português

Projeto final da disciplina de **Aprendizado Profundo (2026.2)**.

[Apresentação](https://canva.link/yl5m91gz3lo63v0)

#### Membros do grupo:
- Arthur Ferreira
- Ian Silva
- João Maria
- Olive Oliveira

## Problema
Dado o texto de uma resenha de filme em português brasileiro, prever a **nota numérica contínua de 1 a 5 estrelas** por meio de modelos de regressão baseados em Deep Learning e Processamento de Linguagem Natural (PLN).

## Dataset
Utilizamos o **UTLC-Movies** (parte do *UTLCorpus*), composto por **1.487.449 avaliações reais de filmes em português brasileiro** coletadas da rede social Filmow, com notas de 1 a 5 estrelas e 10 partições estratificadas oficiais (`kfold_rating`).

- **Fonte:** [UTLC-Movies — Kaggle](https://www.kaggle.com/datasets/fredericods/ptbr-sentiment-analysis-datasets?select=utlc_movies.csv)
- **Pré-processamento:** uso do texto original (`review_text`, preservando acentos, pontuação e capitalização), remoção de nulos, duplicatas e resenhas com menos de 20 caracteres (`1.315.135` válidas após limpeza), e normalização *z-score* do alvo calculada exclusivamente sobre o conjunto de treino (`média 3,92`, `desvio 1,01`).
- **Divisão fixa (respeitando `kfold_rating`):** folds 1–8 para treino (`32.000` amostras estratificadas), fold 9 para validação (`4.000`) e fold 10 para teste (`4.000`).
- **Desbalanceamento:** notas `4` (`37,2%`) e `5` (`33,2%`) representam `70,4%` do treino, enquanto notas `1` (`2,3%`) e `2` (`6,8%`) são minoritárias.

## Modelos Comparados
Todos os modelos foram treinados e avaliados sobre **exatamente o mesmo conjunto de teste** (`4.000` reviews, `kfold_rating == 10`) em [`jupyters/Regressor.ipynb`](jupyters/Regressor.ipynb):

| Modelo | Abordagem | Loss | MAE | RMSE | R² |
| --- | --- | --- | :---: | :---: | :---: |
| **BERTimbau (Huber)** *(final)* | Fine-tuning (`bert-base-portuguese-cased`) | Huber | 0.6033 | **0.7645** | **0.4231** |
| **BERTimbau (MSE)** | Fine-tuning (`bert-base-portuguese-cased`) | MSE | **0.5881** | 0.7654 | 0.4218 |
| **BiLSTM (do zero)** | Baseline neural recorrente | MSE | 0.6638 | 0.8559 | 0.2770 |
| Baseline (média) | Referência trivial | — | 0.7754 | 1.0066 | 0.0000 |

### Principais Resultados e Análise Crítica
- **Modelo final selecionado:** **BERTimbau (Huber)**, vencedor pelo critério de menor **RMSE no teste (`0.7645`)** e maior **R² (`0.4231`)**, em empate técnico com o BERTimbau (MSE), que obteve menor **MAE (`0.5881`)**.
- **Ganho do Transfer Learning:** em relação à **BiLSTM treinada do zero** (`RMSE 0.8559`, `R² 0.2770`), o BERTimbau reduziu o RMSE em **10,7%** e aumentou a variância explicada (R²) em **+52,7%**, além de generalizar bem em frases inéditas com ironia e reviravolta (ex.: *"Meio merda... é o que eu diria se não soubesse nada de cinema..."* → nota `4,48`).
- **Impacto do desbalanceamento:** o erro médio absoluto cresce conforme a frequência da nota diminui — de **`0,329`** na nota `4` (`37,2%` dos dados) até **`1,845`** na nota `1` (`2,3%` dos dados).
- **Casos de falha recorrentes:**
  - *Superestimações:* elogios ao livro original para criticar a adaptação (*"e o livro é tão sensacional!"*, real `1,0` vs. prevista `4,28`) ou comentários curtos sem sentimento explícito (*"Porra, Adam Sandler!"*, real `1,0` vs. prevista `4,25`).
  - *Subestimações:* dupla negação (*"É um louco dizer que esse filme é ruim."*, real `5,0` vs. prevista `2,59`) e palavras literalmente negativas usadas como elogio emocional (*"Eu passei mal de tanto chorar. Sem noção!"*, real `5,0` vs. prevista `3,00`).

## Pesos do Modelo e Slides
Arquivos grandes não são versionados no GitHub:
- **Pesos treinados (`regressor.pt` — BERTimbau Huber):** https://drive.google.com/drive/folders/1LPfJZqO9GgRK3ngCwXL8GOejGyh1wKO_?usp=sharing
- **Slides da apresentação (PDF):** https://drive.google.com/drive/folders/1ndI4g858uSTj3V0dO5ghmAwzdfZDAt2Y?usp=sharing

## Como Executar

### 1. Notebook completo no Google Colab (Treino + Comparação + Interface)
1. Abra [`jupyters/Regressor.ipynb`](jupyters/Regressor.ipynb) no **Google Colab** com GPU habilitada (`Ambiente de execução → Alterar tipo → T4 GPU`).
2. Execute as células em ordem — o notebook baixa o dataset automaticamente via `kagglehub` (ou lê do Google Drive se montado), treina e compara os 3 modelos, gera a análise de erros, salva `regressor.pt` e sobe a interface Gradio ao final.

### 2. Interface Gradio standalone (`app.py`)
Baixe o arquivo `regressor.pt` pelo link na seção anterior e coloque-o em `regressor/regressor.pt`.

No **Google Colab** (sem retreinar):

```bash
git clone https://github.com/JoaoMAraujoJr/BERTimbau-Movie-Rating-Regressor.git
cd BERTimbau-Movie-Rating-Regressor
pip install -q -r requirements.txt
python app.py --share
```

Ou **localmente em ambiente virtual (`.venv`)** no Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

*(Caso queira passar outro caminho para os pesos, use `python app.py --weights <caminho/regressor.pt>`.)*

## Estrutura do Repositório
- `jupyters/Regressor.ipynb` — relatório técnico executável (EDA, pré-processamento, 3 modelos, comparação, análise de falhas e interface).
- `app.py` — interface interativa em Gradio (review → nota numérica + 5 estrelas proporcionais).
- `requirements.txt` — dependências Python.
- `regressor/` — pasta onde colocar o arquivo `regressor.pt` baixado (ignorado no Git pelo tamanho).
- `saved_model/` — arquivos leves do tokenizador do BERTimbau.
