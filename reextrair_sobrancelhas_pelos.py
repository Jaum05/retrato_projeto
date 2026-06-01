"""
reextrair_sobrancelha_pelos.py
================================
Extrai APENAS os pelos das sobrancelhas usando segmentação por cor.
Pixels de pele viram transparentes, só os pelos ficam visíveis.

Como usar:
    py -3.11 reextrair_sobrancelha_pelos.py
"""

import os
import glob
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp

# ─────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────

PASTA_ENTRADA = "rostos_100k"
TAMANHO_SAIDA = 256
PASTAS_SAIDA  = [
    "componentes/masculino",
    "componentes/feminino",
]

# Pontos-chave das sobrancelhas
PONTOS_SOB_ESQ = [46, 107, 52, 66, 55, 65, 53, 63, 70]
PONTOS_SOB_DIR = [276, 336, 282, 296, 285, 295, 283, 293, 300]

# ─────────────────────────────────────────
# MEDIAPIPE
# ─────────────────────────────────────────

face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
)

# ─────────────────────────────────────────
# FUNÇÕES
# ─────────────────────────────────────────

def detectar_landmarks(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(img_rgb)
    if not results.multi_face_landmarks:
        return None
    h, w = img_bgr.shape[:2]
    face = results.multi_face_landmarks[0]
    return np.array(
        [(int(lm.x * w), int(lm.y * h)) for lm in face.landmark],
        dtype=np.int32
    )


def segmentar_pelos(recorte_bgr):
    """
    Segmenta os pelos da sobrancelha por cor.
    Retorna máscara alpha onde pelos = 255, pele = 0.
    """
    # Converte para LAB — melhor para separar pele de pelo
    lab = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2LAB)
    L   = lab[:, :, 0]   # Luminância

    # Converte para HSV também
    hsv = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2HSV)
    S   = hsv[:, :, 1]   # Saturação
    V   = hsv[:, :, 2]   # Valor (brilho)

    # Pelos são mais escuros que a pele circundante
    # Detecta pixels significativamente mais escuros que a média local
    media_L = cv2.GaussianBlur(L, (21, 21), 0).astype(np.float32)
    diff    = media_L - L.astype(np.float32)

    # Threshold adaptativo: pixels mais escuros que a média local
    limiar  = np.percentile(diff, 55)   # 55% mais escuros
    mascara = (diff > limiar).astype(np.uint8) * 255

    # Remove ruído pequeno
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN,  kernel)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)

    # Dilata levemente para pegar bordas dos pelos
    mascara = cv2.dilate(mascara, kernel, iterations=1)

    # Suaviza bordas
    mascara = cv2.GaussianBlur(mascara, (5, 5), 2)

    return mascara


def extrair_sobrancelha(img_bgr, landmarks):
    h, w = img_bgr.shape[:2]

    todos = PONTOS_SOB_ESQ + PONTOS_SOB_DIR
    todos = [i for i in todos if i < len(landmarks)]
    pts   = landmarks[todos]

    xmin = pts[:, 0].min()
    xmax = pts[:, 0].max()
    ymin = pts[:, 1].min()
    ymax = pts[:, 1].max()

    bw = xmax - xmin
    bh = ymax - ymin

    # Margem pequena — só o suficiente para pegar os pelos
    mx    = int(bw * 0.06)
    my_up = int(bh * 1.0)
    my_dn = int(bh * 0.6)

    x1 = max(0, xmin - mx)
    y1 = max(0, ymin - my_up)
    x2 = min(w, xmax + mx)
    y2 = min(h, ymax + my_dn)

    if x2 - x1 < 5 or y2 - y1 < 5:
        return None

    recorte = img_bgr[y1:y2, x1:x2].copy()

    # Segmenta pelos
    alpha = segmentar_pelos(recorte)

    # Verifica se encontrou pelos (se tudo virou transparente, falhou)
    if alpha.max() < 50:
        return None

    # Monta RGBA
    rgb     = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
    img_rgb = Image.fromarray(rgb, "RGB")
    img_rgb.thumbnail((TAMANHO_SAIDA, TAMANHO_SAIDA), Image.LANCZOS)

    alpha_pil = Image.fromarray(alpha, "L")
    alpha_pil = alpha_pil.resize(img_rgb.size, Image.LANCZOS)

    resultado = img_rgb.convert("RGBA")
    resultado.putalpha(alpha_pil)
    return resultado


# ─────────────────────────────────────────
# LIMPAR E PROCESSAR
# ─────────────────────────────────────────

def limpar():
    print("🗑  Limpando sobrancelhas antigas...")
    for pasta_base in PASTAS_SAIDA:
        pasta    = os.path.join(pasta_base, "sobrancelha")
        os.makedirs(pasta, exist_ok=True)
        arquivos = (glob.glob(os.path.join(pasta, "*.png")) +
                    glob.glob(os.path.join(pasta, "*.jpg")))
        for arq in arquivos:
            os.remove(arq)
        print(f"   ✅ {pasta}/ ({len(arquivos)} removidos)")
    print()


def processar():
    fotos = sorted(
        glob.glob(os.path.join(PASTA_ENTRADA, "*.jpg")) +
        glob.glob(os.path.join(PASTA_ENTRADA, "*.png"))
    )

    if not fotos:
        print(f"❌ Nenhuma foto em '{PASTA_ENTRADA}/'")
        return

    limpar()

    print(f"✂️  Extraindo sobrancelhas de {len(fotos)} fotos...")
    print()

    sucesso = falhas = 0

    for i, caminho in enumerate(fotos):
        img_bgr = cv2.imread(caminho)
        if img_bgr is None:
            falhas += 1
            continue

        landmarks = detectar_landmarks(img_bgr)
        if landmarks is None:
            print(f"  ⚠️  {i+1:03d} — nenhum rosto")
            falhas += 1
            continue

        resultado = extrair_sobrancelha(img_bgr, landmarks)
        if resultado is None:
            print(f"  ⚠️  {i+1:03d} — falhou na segmentação")
            falhas += 1
            continue

        for pasta_base in PASTAS_SAIDA:
            nome = os.path.join(pasta_base, "sobrancelha",
                                f"sobrancelha_{i:03d}.png")
            resultado.save(nome)

        print(f"  ✅ {i+1:03d}/{len(fotos)} — sobrancelha_{i:03d}.png")
        sucesso += 1

    print()
    print("═" * 50)
    print(f"✅ Sobrancelhas extraídas: {sucesso}")
    if falhas:
        print(f"⚠️  Falhas: {falhas}")
    print()
    print("Próximo passo:")
    print("  py -3.11 main.py")


if __name__ == "__main__":
    processar()
    face_mesh.close()