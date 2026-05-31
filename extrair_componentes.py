"""
extrair_componentes_100k.py
============================
Extrai componentes faciais (olhos, nariz, boca, sobrancelha, cabelo)
de rostos do 100k-faces com máscaras convexas suaves e fundo transparente.

- Apaga os componentes antigos do LFW automaticamente
- Salva direto em componentes/masculino/ e componentes/feminino/

Como usar:
    py -3.11 extrair_componentes_100k.py
"""

import os
import glob
import shutil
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

# Salva nas duas pastas (masculino e feminino usam os mesmos componentes)
PASTAS_SAIDA = [
    "componentes/masculino",
    "componentes/feminino",
]

PARTES = ["olhos", "nariz", "boca", "sobrancelha", "cabelo"]

# ─────────────────────────────────────────
# ÍNDICES MEDIAPIPE FACEMESH
# ─────────────────────────────────────────

REGIOES = {
    "olhos": [
        33, 7, 163, 144, 145, 153, 154, 155, 133,
        173, 157, 158, 159, 160, 161, 246,
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398,
        168, 6, 197, 195, 5,
    ],
    "sobrancelha": [
        70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
        300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
        9, 8, 168,
    ],
    "nariz": [
        1, 2, 3, 4, 5, 6,
        44, 45, 220, 115, 48,
        274, 275, 440, 344, 278,
        294, 19, 125,
        102, 209, 49, 129,
        331, 358, 279, 429,
        64, 60, 99, 97, 2,
    ],
    "boca": [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
        375, 321, 405, 314, 17, 84, 181, 91, 146,
        76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306,
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
        95, 88, 178, 87, 14, 317, 402, 318, 324, 325,
    ],
    "cabelo": [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
        361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93,
        234, 127, 162, 21, 54, 103, 67, 109,
    ],
}

MARGEM = {
    "olhos":       0.45,
    "sobrancelha": 0.55,
    "nariz":       0.40,
    "boca":        0.40,
    "cabelo":      1.20,
}

# ─────────────────────────────────────────
# LIMPAR COMPONENTES ANTIGOS
# ─────────────────────────────────────────

def limpar_componentes_antigos():
    print("🗑  Limpando componentes antigos do LFW...")
    for pasta_base in PASTAS_SAIDA:
        for parte in PARTES:
            pasta = os.path.join(pasta_base, parte)
            if os.path.isdir(pasta):
                arquivos = glob.glob(os.path.join(pasta, "*.png")) + \
                           glob.glob(os.path.join(pasta, "*.jpg"))
                for arq in arquivos:
                    os.remove(arq)
                print(f"   ✅ Limpou {pasta}/ ({len(arquivos)} arquivos removidos)")
            else:
                os.makedirs(pasta, exist_ok=True)
                print(f"   📁 Criou {pasta}/")
    print()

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
    face  = results.multi_face_landmarks[0]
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


def bbox_com_margem(pontos, img_shape, margem_pct):
    h, w = img_shape[:2]
    x_min, y_min = pontos.min(axis=0)
    x_max, y_max = pontos.max(axis=0)
    bw, bh = x_max - x_min, y_max - y_min
    mx, my = int(bw * margem_pct), int(bh * margem_pct)
    return (
        max(0, x_min - mx), max(0, y_min - my),
        min(w, x_max + mx), min(h, y_max + my)
    )


def extrair_regiao(img_bgr, landmarks, regiao, margem_pct):
    indices = [i for i in REGIOES[regiao] if i < len(landmarks)]
    if len(indices) < 3:
        return None

    pontos = landmarks[indices]

    if regiao == "cabelo":
        h, w        = img_bgr.shape[:2]
        y_min_testa = pontos[:, 1].min()
        extensao    = int((pontos[:, 1].max() - y_min_testa) * 1.5)
        extras = [[x, max(0, y_min_testa - extensao)] for x in range(0, w, 30)]
        pontos = np.vstack([pontos, extras])

    x1, y1, x2, y2 = bbox_com_margem(pontos, img_bgr.shape, margem_pct)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None

    recorte = img_bgr[y1:y2, x1:x2].copy()

    pontos_rel = pontos.copy()
    pontos_rel[:, 0] = np.clip(pontos_rel[:, 0] - x1, 0, x2 - x1 - 1)
    pontos_rel[:, 1] = np.clip(pontos_rel[:, 1] - y1, 0, y2 - y1 - 1)

    alpha   = criar_mascara_suave(recorte.shape, pontos_rel)
    rgb     = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
    rgba    = np.dstack([rgb, alpha])
    img_pil = Image.fromarray(rgba, "RGBA")
    img_pil.thumbnail((TAMANHO_SAIDA, TAMANHO_SAIDA), Image.LANCZOS)
    return img_pil


# ─────────────────────────────────────────
# PROCESSAMENTO PRINCIPAL
# ─────────────────────────────────────────

def processar():
    fotos = sorted(
        glob.glob(os.path.join(PASTA_ENTRADA, "*.jpg")) +
        glob.glob(os.path.join(PASTA_ENTRADA, "*.png"))
    )

    if not fotos:
        print(f"❌ Nenhuma foto encontrada em '{PASTA_ENTRADA}/'")
        print("   Execute baixar_100k_faces.py primeiro.")
        return

    limpar_componentes_antigos()

    contadores = {r: 0 for r in REGIOES}
    falhas     = 0

    print(f"📂 Processando {len(fotos)} fotos...")
    print()

    for i, caminho in enumerate(fotos):
        img_bgr   = cv2.imread(caminho)
        if img_bgr is None:
            print(f"  ⚠️  {i+1:03d} — erro ao ler: {caminho}")
            falhas += 1
            continue

        landmarks = detectar_landmarks(img_bgr)
        if landmarks is None:
            print(f"  ⚠️  {i+1:03d} — nenhum rosto: {os.path.basename(caminho)}")
            falhas += 1
            continue

        sucesso = []
        for regiao, margem in MARGEM.items():
            componente = extrair_regiao(img_bgr, landmarks, regiao, margem)
            if componente is None:
                continue

            # Salva em masculino E feminino
            for pasta_base in PASTAS_SAIDA:
                nome = os.path.join(pasta_base, regiao, f"{regiao}_{i:03d}.png")
                componente.save(nome)

            contadores[regiao] += 1
            sucesso.append(regiao)

        status = "✅" if len(sucesso) == len(REGIOES) else "⚡"
        print(f"  {status} {i+1:03d}/{len(fotos)} — {os.path.basename(caminho)} "
              f"→ {', '.join(sucesso)}")

    print()
    print("═" * 50)
    print("✅ Extração concluída!")
    print()
    for regiao, total in contadores.items():
        print(f"   {regiao:<15} {total} componentes")
    if falhas:
        print(f"\n   ⚠️  {falhas} fotos puladas")
    print()
    print("Próximo passo:")
    print("  py -3.11 main.py")


if __name__ == "__main__":
    processar()
    face_mesh.close()