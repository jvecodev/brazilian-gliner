"""Demo do brgliner no Hugging Face Spaces (Gradio, CPU grátis).

Localmente, com um modelo da sua máquina:
    BRGLINER_MODEL=data/runs/brgliner-lora-v1/merged python space/app.py

No Space, o usuário no modelo padrão abaixo é preenchido pelo `scripts/prepare_hf.py`, que monta a
pasta data/release/space com este arquivo, o requirements.txt e o README.md do Space.
"""

from __future__ import annotations

import os

import gradio as gr

from brgliner import Anonymizer, Detector, Span

MODEL = os.environ.get("BRGLINER_MODEL", "{HF_USER}/brgliner-pii-v1")
MAX_CHARS = 5_000  # a CPU grátis do Space é lenta: textos maiores, só com o pacote

STRATEGIES = {
    "Etiqueta ([CPF])": "tag",
    "Máscara (***.982.247-**)": "mask",
    "Dados falsos (outro CPF válido)": "fake",
}

EXAMPLES = [
    "Eu, Carla Mendes Rocha, brasileira, nascida em 14/02/1987, CPF 529.982.247-25, residente na "
    "Rua das Flores, 42, Jardim América, CEP 01310-100, declaro que... Carla assina.",
    "oi! sou o Pedro, meu pix é pedro.alves@exemplo.com.br e meu zap (11) 98765-4321",
    "Autos nº 0000001-91.2024.8.26.0100. Autor: Roberto Lima Souza, OAB/SP 123.456, CNH "
    "66048764770, veículo placa BRA2E19, RENAVAM 00639884962.",
]

detector = Detector.from_pretrained(MODEL, device="cpu")


def highlight(text: str, spans: list[Span]) -> list[tuple[str, str | None]]:
    """O texto em pedaços, com o rótulo nos pedaços que são dado pessoal."""
    pieces: list[tuple[str, str | None]] = []
    cursor = 0
    for span in spans:
        if span.start > cursor:
            pieces.append((text[cursor : span.start], None))
        pieces.append((span.text, span.label))
        cursor = span.end
    if cursor < len(text):
        pieces.append((text[cursor:], None))
    return pieces


def run(text: str, strategy: str) -> tuple[list[tuple[str, str | None]], str]:
    text = text[:MAX_CHARS]
    spans = detector.detect(text)
    return highlight(text, spans), Anonymizer(STRATEGIES[strategy]).apply(text, spans)


with gr.Blocks(title="brgliner", analytics_enabled=False) as demo:
    gr.Markdown(
        "# brgliner: dados pessoais brasileiros\n"
        "Acha e anonimiza CPF, CNPJ, RG, CNH, PIS, título de eleitor, cartão do SUS, processo, "
        "OAB, placa, RENAVAM, chave PIX, conta, CEP, nomes, endereços, telefones, e-mails e "
        "datas de nascimento. [Código](https://github.com/jvecodev/brazilian-gliner) · "
        f"[modelo](https://huggingface.co/{MODEL})\n\n"
        "⚠️ **Não cole dados reais.** O texto é processado nos servidores do Hugging Face. "
        "Para dados de verdade, instale o pacote e rode na sua máquina: `pip install brgliner`."
    )
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Texto", lines=8, max_length=MAX_CHARS)
            strategy = gr.Radio(list(STRATEGIES), value=next(iter(STRATEGIES)), label="Trocar por")
            button = gr.Button("Anonimizar", variant="primary")
        with gr.Column():
            found = gr.HighlightedText(label="O que foi encontrado", show_legend=True)
            result = gr.Textbox(label="Texto anonimizado", lines=8, buttons=["copy"])
    gr.Examples(EXAMPLES, inputs=text)
    button.click(run, inputs=[text, strategy], outputs=[found, result])

if __name__ == "__main__":
    demo.launch()
