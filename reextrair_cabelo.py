"""
reextrair_cabelo.py
====================
Reextrai APENAS os componentes de cabelo, apagando os antigos.
Mantém boca, nariz, olhos e sobrancelha intactos.

Como usar:
    py -3.11 reextrair_cabelo.py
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
FADE_BORDA    = 18

PASTAS_SAIDA = [
    "componentes/masculino",
    "componentes/feminino",
]

# Contorno do cabelo (testa + têmporas)
PONTOS_CABELO = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
]

# Contorno oval do rosto (para subtrair)
CONTORNO_ROSTO = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109, 10
]

MARGEM_CABELO = 1.20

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


def criar_mascara_suave(shape, pontos, fade=FADE_BORDA):
    h, w    = shape[:2]
    mascara = np.zeros((h, w), dtype=np.uint8)
    hull    = cv2.convexHull(pontos)
    cv2.fillConvexPoly(mascara, hull, 255)
    return cv2.GaussianBlur(mascara, (fade * 2 + 1, fade * 2 + 1), fade)


def extrair_cabelo(img_bgr, landmarks):
    h, w = img_bgr.shape[:2]

    # Pontos do cabelo
    indices = [i for i in PONTOS_CABELO if i < len(landmarks)]
    pontos  = landmarks[indices]

    # Estende para cima para pegar o topo do cabelo
    y_min_testa = pontos[:, 1].min()
    extensao    = int((pontos[:, 1].max() - y_min_testa) * 1.5)
    extras = [
        [0,          max(0, y_min_testa - extensao)],
        [w // 4,     max(0, y_min_testa - extensao)],
        [w // 2,     max(0, y_min_testa - extensao)],
        [3 * w // 4, max(0, y_min_testa - extensao)],
        [w - 1,      max(0, y_min_testa - extensao)],
        [0,          0],
        [w - 1,      0],
    ]
    pontos = np.vstack([pontos, extras])

    # Bounding box com margem
    x_min, y_min = pontos.min(axis=0)
    x_max, y_max = pontos.max(axis=0)
    bw, bh = x_max - x_min, y_max - y_min
    mx, my = int(bw * MARGEM_CABELO), int(bh * MARGEM_CABELO)
    x1 = max(0, x_min - mx)
    y1 = max(0, y_min - my)
    x2 = min(w, x_max + mx)
    y2 = min(h, y_max + my)

    if x2 - x1 < 10 or y2 - y1 < 10:
        return None

    recorte = img_bgr[y1:y2, x1:x2].copy()

    # Ajusta pontos para coordenadas do recorte
    pontos_rel = pontos.copy()
    pontos_rel[:, 0] = np.clip(pontos_rel[:, 0] - x1, 0, x2 - x1 - 1)
    pontos_rel[:, 1] = np.clip(pontos_rel[:, 1] - y1, 0, y2 - y1 - 1)

    # Máscara total do cabelo
    alpha_total = criar_mascara_suave(recorte.shape, pontos_rel)

    # Máscara do rosto para subtrair
    indices_rosto = [i for i in CONTORNO_ROSTO if i < len(landmarks)]
    pts_rosto     = landmarks[indices_rosto].copy()
    pts_rosto[:, 0] = np.clip(pts_rosto[:, 0] - x1, 0, x2 - x1 - 1)
    pts_rosto[:, 1] = np.clip(pts_rosto[:, 1] - y1, 0, y2 - y1 - 1)

    mascara_rosto = np.zeros(recorte.shape[:2], dtype=np.uint8)
    hull_rosto    = cv2.convexHull(pts_rosto)
    cv2.fillConvexPoly(mascara_rosto, hull_rosto, 255)
    mascara_rosto = cv2.dilate(mascara_rosto, np.ones((15, 15), np.uint8))
    mascara_rosto = cv2.GaussianBlur(
        mascara_rosto,
        (FADE_BORDA * 2 + 1, FADE_BORDA * 2 + 1),
        FADE_BORDA
    )

    # Subtrai rosto do cabelo
    alpha = np.clip(
        alpha_total.astype(np.int32) - mascara_rosto.astype(np.int32),
        0, 255
    ).astype(np.uint8)

    rgb = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)

    # Cria imagem RGB e aplica alpha separadamente (mais confiável)
    img_rgb = Image.fromarray(rgb, "RGB")
    img_rgb.thumbnail((TAMANHO_SAIDA, TAMANHO_SAIDA), Image.LANCZOS)

    alpha_pil = Image.fromarray(alpha, "L")
    alpha_pil = alpha_pil.resize(img_rgb.size, Image.LANCZOS)

    img_pil = img_rgb.convert("RGBA")
    img_pil.putalpha(alpha_pil)

    return img_pil


# ─────────────────────────────────────────
# LIMPAR CABELOS ANTIGOS
# ─────────────────────────────────────────

def limpar_cabelos_antigos():
    print("🗑  Limpando cabelos antigos...")
    for pasta_base in PASTAS_SAIDA:
        pasta = os.path.join(pasta_base, "cabelo")
        os.makedirs(pasta, exist_ok=True)
        arquivos = glob.glob(os.path.join(pasta, "*.png")) + \
                   glob.glob(os.path.join(pasta, "*.jpg"))
        for arq in arquivos:
            os.remove(arq)
        print(f"   ✅ {pasta}/ ({len(arquivos)} removidos)")
    print()


# ─────────────────────────────────────────
# PROCESSAMENTO
# ─────────────────────────────────────────

def processar():
    fotos = sorted(
        glob.glob(os.path.join(PASTA_ENTRADA, "*.jpg")) +
        glob.glob(os.path.join(PASTA_ENTRADA, "*.png"))
    )

    if not fotos:
        print(f"❌ Nenhuma foto em '{PASTA_ENTRADA}/'")
        return

    limpar_cabelos_antigos()

    print(f"✂️  Extraindo cabelos de {len(fotos)} fotos...")
    print()

    sucesso = 0
    falhas  = 0

    for i, caminho in enumerate(fotos):
        img_bgr   = cv2.imread(caminho)
        if img_bgr is None:
            print(f"  ⚠️  {i+1:03d} — erro ao ler")
            falhas += 1
            continue

        landmarks = detectar_landmarks(img_bgr)
        if landmarks is None:
            print(f"  ⚠️  {i+1:03d} — nenhum rosto detectado")
            falhas += 1
            continue

        componente = extrair_cabelo(img_bgr, landmarks)
        if componente is None:
            print(f"  ⚠️  {i+1:03d} — falhou na extração")
            falhas += 1
            continue

        for pasta_base in PASTAS_SAIDA:
            nome = os.path.join(pasta_base, "cabelo", f"cabelo_{i:03d}.png")
            componente.save(nome)

        print(f"  ✅ {i+1:03d}/{len(fotos)} — cabelo_{i:03d}.png")
        sucesso += 1

    print()
    print("═" * 50)
    print(f"✅ Cabelos extraídos: {sucesso}")
    if falhas:
        print(f"⚠️  Falhas: {falhas}")
    print()
    print("Próximo passo:")
    print("  py -3.11 main.py")


if __name__ == "__main__":
    processar()
    face_mesh.close()