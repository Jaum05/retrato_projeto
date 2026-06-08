"""
classificar_genero_e_separar.py
================================
1. Classifica os rostos em rostos_100k/ por gênero usando DeepFace
2. Filtra rostos com óculos via OpenCV Haar Cascade
3. Salva dois arquivos de lista:
       rostos_masculino.txt
       rostos_feminino.txt
4. Chama extrair_componentes_100k.py passando as listas separadas

NÃO usa mediapipe neste script — evita conflitos de dependência.
A extração usa o mediapipe já funcionando no extrair_componentes_100k.py.

Dependências:
    pip install deepface tf-keras opencv-python pillow

Como usar:
    py -3.11 classificar_genero_e_separar.py
"""

import os
import sys
import glob
import subprocess
import cv2
import numpy as np

# ─────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────

PASTA_ENTRADA     = "rostos_100k"
LISTA_MASCULINO   = "rostos_masculino.txt"
LISTA_FEMININO    = "rostos_feminino.txt"

# ─────────────────────────────────────────
# FILTRO DE ÓCULOS — Haar Cascade (OpenCV)
# ─────────────────────────────────────────

def tem_oculos(caminho):
    """
    Detecta óculos combinando duas técnicas:

    1. Detecção de bordas horizontais na região dos olhos —
       armações de óculos criam linhas horizontais retas fortes
       que não aparecem em rostos sem óculos.

    2. Análise de pixels escuros contínuos na faixa dos olhos —
       a armação forma uma barra escura contínua entre os dois olhos.

    Calibrado para rostos sintéticos do thispersondoesnotexist.
    """
    img = cv2.imread(caminho)
    if img is None:
        return False

    h, w = img.shape[:2]

    # ── Região dos olhos: 25% a 50% da altura da imagem
    y1 = int(h * 0.25)
    y2 = int(h * 0.50)
    faixa = img[y1:y2, int(w*0.1):int(w*0.9)]  # ignora bordas laterais

    cinza = cv2.cvtColor(faixa, cv2.COLOR_BGR2GRAY)

    # ── Técnica 1: bordas horizontais fortes (armação de óculos)
    # Kernel que detecta linhas horizontais
    kernel_h = np.array([[-1, -1, -1],
                          [ 2,  2,  2],
                          [-1, -1, -1]], dtype=np.float32)
    bordas_h = cv2.filter2D(cinza.astype(np.float32), -1, kernel_h)
    bordas_h = np.clip(bordas_h, 0, 255).astype(np.uint8)

    # Limiariza: apenas bordas muito fortes
    _, mask_bordas = cv2.threshold(bordas_h, 60, 255, cv2.THRESH_BINARY)

    # Conta pixels de borda horizontal em cada linha
    contagem_por_linha = mask_bordas.sum(axis=1) / 255
    max_linha = contagem_por_linha.max()

    # Óculos criam linhas horizontais que cobrem >30% da largura
    limiar_borda = faixa.shape[1] * 0.30
    tem_borda_forte = bool(max_linha > limiar_borda)

    # ── Técnica 2: faixa escura contínua entre os olhos (ponte dos óculos)
    # Região central (entre os dois olhos)
    cx1 = int(faixa.shape[1] * 0.35)
    cx2 = int(faixa.shape[1] * 0.65)
    centro = cinza[:, cx1:cx2]

    # Pixels muito escuros na região central = armação/ponte
    pixels_escuros = (centro < 60).sum()
    total_pixels   = centro.size
    proporcao_escura = pixels_escuros / total_pixels if total_pixels > 0 else 0
    tem_ponte_escura = proporcao_escura > 0.18

    # Descarta SOMENTE se AMBAS as técnicas concordarem
    return tem_borda_forte and tem_ponte_escura


# ─────────────────────────────────────────
# CLASSIFICAÇÃO DE GÊNERO — DeepFace
# ─────────────────────────────────────────

def classificar(fotos):
    try:
        from deepface import DeepFace
    except ImportError:
        print("❌ DeepFace não encontrado.")
        print("   Instale com: py -3.11 -m pip install deepface tf-keras")
        sys.exit(1)

    masculino  = []
    feminino   = []
    oculos_skip = 0
    falhas     = 0
    total      = len(fotos)

    print(f"🔍 Processando {total} rostos...")
    print(f"   (gênero com DeepFace  +  óculos com OpenCV Haar)\n")

    for i, caminho in enumerate(fotos):
        base = os.path.basename(caminho)
        prefixo = f"  {i+1:03d}/{total} — {base:22s}"

        # ── Filtro de óculos primeiro (mais rápido)
        if tem_oculos(caminho):
            print(f"{prefixo} 🕶  DESCARTADO (óculos)")
            oculos_skip += 1
            continue

        # ── Classificar gênero
        try:
            analise = DeepFace.analyze(
                img_path          = caminho,
                actions           = ["gender"],
                enforce_detection = False,
                silent            = True,
            )
            if isinstance(analise, list):
                analise = analise[0]

            generos   = analise.get("gender", {})
            prob_masc = generos.get("Man",   0)
            prob_fem  = generos.get("Woman", 0)

            if prob_masc >= prob_fem:
                masculino.append(caminho)
                print(f"{prefixo} ♂  masculino  "
                      f"(H:{prob_masc:5.1f}% / M:{prob_fem:5.1f}%)")
            else:
                feminino.append(caminho)
                print(f"{prefixo} ♀  feminino   "
                      f"(H:{prob_masc:5.1f}% / M:{prob_fem:5.1f}%)")

        except Exception as e:
            print(f"{prefixo} ⚠️  falhou: {e}")
            falhas += 1

    # ── Resumo
    print()
    print("═" * 55)
    print(f"  ♂  Masculino:          {len(masculino)}")
    print(f"  ♀  Feminino:           {len(feminino)}")
    print(f"  🕶  Descartados (óculos): {oculos_skip}")
    if falhas:
        print(f"  ⚠️  Falhas:             {falhas}")
    print()

    return masculino, feminino


# ─────────────────────────────────────────
# SALVAR LISTAS
# ─────────────────────────────────────────

def salvar_lista(caminhos, arquivo):
    with open(arquivo, "w", encoding="utf-8") as f:
        for c in caminhos:
            f.write(c + "\n")
    print(f"  💾 {arquivo}  ({len(caminhos)} rostos)")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    fotos = sorted(
        glob.glob(os.path.join(PASTA_ENTRADA, "*.jpg")) +
        glob.glob(os.path.join(PASTA_ENTRADA, "*.png"))
    )

    if not fotos:
        print(f"❌ Nenhuma foto encontrada em '{PASTA_ENTRADA}/'")
        print("   Execute baixar_100k_faces.py primeiro.")
        sys.exit(1)

    # 1. Classifica e filtra
    masculino, feminino = classificar(fotos)

    if not masculino and not feminino:
        print("❌ Nenhum rosto classificado.")
        sys.exit(1)

    # 2. Salva listas
    print("📝 Salvando listas...")
    salvar_lista(masculino, LISTA_MASCULINO)
    salvar_lista(feminino,  LISTA_FEMININO)
    print()

    # 3. Chama extração separada por gênero
    print("⚙️  Iniciando extração de componentes...\n")

    script_extracao = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "extrair_componentes_separado.py"
    )

    if not os.path.exists(script_extracao):
        print("⚠️  extrair_componentes_separado.py não encontrado.")
        print("   As listas foram salvas. Rode manualmente:")
        print(f"     py -3.11 extrair_componentes_separado.py")
        return

    result = subprocess.run(
        [sys.executable, script_extracao],
        check=False
    )

    if result.returncode != 0:
        print("⚠️  Extração terminou com erros. Verifique acima.")
    else:
        print("\n✅ Tudo concluído! Rode: py -3.11 main.py")


if __name__ == "__main__":
    main()