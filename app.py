"""Interface web PotiCRITIC (Gradio): converte uma review de filme em nota (1-5) e estrelas."""

import argparse
import os

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

WEIGHTS_CANDIDATES = [
    "saved_model/regressor.pt",
    "Drive/PROJETO FINAL/pesos/regressor.pt",
    "/content/models/bertimbau_regressor/regressor.pt",
    "/content/drive/MyDrive/PROJETO FINAL/pesos/regressor.pt",
]

EXEMPLOS = [
    ["Um filme incrível, roteiro afiado e atuações impecáveis. Recomendo demais!"],
    ["Que filme bosta!! Perda de tempo, roteiro fraco e final sem sentido."],
    ["É um filme ok, tem bons momentos mas se arrasta bastante no meio."],
    ["Meio merda... é o que eu diria se não soubesse nada de cinema; esse é o melhor filme que já vi."],
]


class RegressorBERT(nn.Module):
    def __init__(self, model_name, dropout=0.2, pretrained=True):
        super().__init__()
        if pretrained:
            self.bert = AutoModel.from_pretrained(model_name)
        else:
            # Na inferencia os pesos ja vem do regressor.pt; basta baixar o config.json (647 B)
            self.bert = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls = outputs.last_hidden_state[:, 0]
        return self.output_layer(self.dropout(cls)).squeeze(-1)


def localizar_pesos(caminho_informado=None):
    candidatos = [caminho_informado] if caminho_informado else WEIGHTS_CANDIDATES
    for caminho in candidatos:
        if caminho and os.path.isfile(caminho):
            return caminho
    raise FileNotFoundError(
        "Arquivo regressor.pt não encontrado. Informe o caminho com --weights <caminho/regressor.pt>."
    )


def carregar_modelo(weights_path, tokenizer_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    cfg = checkpoint["config"]

    # Tenta tokenizador na pasta dos pesos, depois saved_model/ e por fim HuggingFace
    pasta_pesos = os.path.dirname(os.path.abspath(weights_path))
    if tokenizer_dir and os.path.isdir(tokenizer_dir):
        tok_src = tokenizer_dir
    elif os.path.isfile(os.path.join(pasta_pesos, "tokenizer_config.json")):
        tok_src = pasta_pesos
    elif os.path.isfile("saved_model/tokenizer_config.json"):
        tok_src = "saved_model"
    else:
        tok_src = cfg["model_name"]

    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    model = RegressorBERT(cfg["model_name"], cfg.get("dropout", 0.2), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, tokenizer, checkpoint["normalizacao"], cfg.get("max_len", 256), device


def preenchimentos_estrelas(nota):
    nota_clip = float(np.clip(nota, 0.0, 5.0))
    return [round(max(0.0, min(100.0, (nota_clip - i) * 100.0)), 1) for i in range(5)]


def renderizar_resultado_html(nota):
    nota_clip = float(np.clip(nota, 1.0, 5.0))
    estrelas_svg = []
    for i, pct in enumerate(preenchimentos_estrelas(nota_clip)):
        grad_id = f"star-grad-{i}-{int(nota_clip * 1000)}"
        estrelas_svg.append(
            f'<svg viewBox="0 0 24 24" width="58" height="58" aria-label="Estrela {i + 1}">'
            f"<defs>"
            f'<linearGradient id="{grad_id}" x1="0%" y1="0%" x2="100%" y2="0%">'
            f'<stop offset="{pct:.1f}%" stop-color="#f5b301"/>'
            f'<stop offset="{pct:.1f}%" stop-color="#ffffff"/>'
            f"</linearGradient>"
            f"</defs>"
            f'<polygon points="12,2 15.09,8.26 22,9.27 17,14.14 18.18,21.02 12,17.77 '
            f'5.82,21.02 7,14.14 2,9.27 8.91,8.26" '
            f'fill="url(#{grad_id})" stroke="#111827" stroke-width="1.5" stroke-linejoin="round"/>'
            f"</svg>"
        )

    nota_pt = f"{nota_clip:.1f}".replace(".", ",")
    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;gap:18px;padding:18px 8px;">
      <div style="display:flex;gap:10px;justify-content:center;flex-wrap:wrap;">
        {''.join(estrelas_svg)}
      </div>
      <svg viewBox="0 0 120 120" width="164" height="164" role="img" aria-label="Nota {nota_pt}">
        <polygon points="60,4 70,17 87,11 90,27 108,30 102,46 116,58 103,69 109,86 92,89 89,107 73,101 60,116 47,101 31,107 28,89 11,86 17,69 4,58 18,46 12,30 30,27 33,11 50,17"
                 fill="#f5b301" stroke="#111827" stroke-width="2.5" stroke-linejoin="round"/>
        <text x="60" y="50" text-anchor="middle" fill="#111827" font-family="sans-serif" font-size="14" font-weight="700">Nota</text>
        <text x="60" y="80" text-anchor="middle" fill="#111827" font-family="sans-serif" font-size="30" font-weight="900">{nota_pt}</text>
      </svg>
    </div>
    """


def criar_interface(model, tokenizer, normalizacao, max_len, device):
    @torch.no_grad()
    def avaliar_review(texto):
        if not texto or not texto.strip():
            return "<p style='text-align:center;color:#6b7280;'>Digite uma review para prever a nota.</p>"
        enc = tokenizer(
            [texto.strip()],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        saida = float(model(**enc).float().cpu().numpy()[0])
        nota = saida * normalizacao["desvio"] + normalizacao["media"]
        nota = float(np.clip(nota, normalizacao["minimo"], normalizacao["maximo"]))
        return renderizar_resultado_html(nota)

    with gr.Blocks(title="PotiCRITIC") as demo:
        gr.Markdown(
            "<h1 style='text-align:center;margin-bottom:4px;'>PotiCRITIC</h1>"
            "<h3 style='text-align:center;margin-top:0;font-weight:500;'>Insira sua Review</h3>"
        )
        entrada = gr.Textbox(
            show_label=False,
            placeholder="Ex.: Que filme incrível, me prendeu do início ao fim!",
            lines=3,
        )
        botao = gr.Button("Prever Nota", variant="primary")
        saida = gr.HTML()

        gr.Examples(
            examples=EXEMPLOS,
            inputs=[entrada],
            label="Exemplos rápidos (fora do dataset)",
        )
        botao.click(fn=avaliar_review, inputs=entrada, outputs=saida)
        entrada.submit(fn=avaliar_review, inputs=entrada, outputs=saida)

    return demo


def _self_test():
    assert preenchimentos_estrelas(3.4) == [100.0, 100.0, 100.0, 40.0, 0.0]
    assert preenchimentos_estrelas(1.0) == [100.0, 0.0, 0.0, 0.0, 0.0]
    assert preenchimentos_estrelas(5.0) == [100.0, 100.0, 100.0, 100.0, 100.0]
    html = renderizar_resultado_html(3.4)
    assert "3,4" in html and 'offset="40.0%"' in html
    print("Self-test OK.")


def main():
    parser = argparse.ArgumentParser(description="Executa a interface Gradio do PotiCRITIC.")
    parser.add_argument("--weights", default=None, help="Caminho para o arquivo regressor.pt")
    parser.add_argument("--tokenizer", default=None, help="Pasta com tokenizer_config.json")
    parser.add_argument("--share", action="store_true", help="Gera link público Gradio (útil no Colab)")
    parser.add_argument("--self-test", action="store_true", help="Valida a renderização das estrelas sem carregar pesos")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    weights_path = localizar_pesos(args.weights)
    print(f"Carregando modelo de: {weights_path}")
    model, tokenizer, normalizacao, max_len, device = carregar_modelo(weights_path, args.tokenizer)
    demo = criar_interface(model, tokenizer, normalizacao, max_len, device)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
