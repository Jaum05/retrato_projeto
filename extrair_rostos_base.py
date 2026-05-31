"""
extrair_rostos_base.py
=======================
Extrai o oval do rosto (só a pele) dos rostos do 100k-faces.
Remove: cabelo, fundo, olhos, sobrancelhas, nariz e boca.
Resultado: rosto "neutro" para servir de base na montagem.

Como usar:
    py -3.11 extrair_rostos_base.py

Resultado:
    faces/masculino/ e faces/feminino/ com os rostos base PNG transparentes.
"""

import os
import glob
import cv2
import numpy as np
from PIL import Image
import json
import mediapipe as mp

# ─────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────

PASTA_ENTRADA = "rostos_100k"
TAMANHO_SAIDA = (600, 600)
FADE_BORDA    = 20

PASTAS_SAIDA = [
    "faces/masculino",
    "faces/feminino",
]

# ─────────────────────────────────────────
# ÍNDICES MEDIAPIPE
# ─────────────────────────────────────────

# Contorno oval do rosto (silhueta facial)
CONTORNO_ROSTO = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
]

# Regiões a apagar (olhos, sobrancelhas, nariz, boca)
REGIOES_APAGAR = {
    "olho_esq": [
        33, 7, 163, 144, 145, 153, 154, 155, 133,
        173, 157, 158, 159, 160, 161, 246,
    ],
    "olho_dir": [
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398,
    ],
    "sobrancelha_esq": [
        70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    ],
    "sobrancelha_dir": [
        300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
    ],
    "nariz": [
        1, 2, 3, 4, 5, 6, 44, 45, 220, 115, 48,
        274, 275, 440, 344, 278, 294, 19, 125,
    ],
    "boca": [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
        375, 321, 405, 314, 17, 84, 181, 91, 146,
        76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306,
    ],
}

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


def mascara_suave(shape, pontos, fade=FADE_BORDA, expandir=0):
    """Cria máscara com fade nas bordas. expandir > 0 dilata a região."""
    h, w    = shape[:2]
    m       = np.zeros((h, w), dtype=np.uint8)
    hull    = cv2.convexHull(pontos)
    cv2.fillConvexPoly(m, hull, 255)
    if expandir > 0:
        m = cv2.dilate(m, np.ones((expandir, expandir), np.uint8))
    return cv2.GaussianBlur(m, (fade * 2 + 1, fade * 2 + 1), fade)


def extrair_rosto_base(img_bgr, landmarks):
    h, w = img_bgr.shape[:2]

    # ── 1. Máscara do oval do rosto
    idx_rosto = [i for i in CONTORNO_ROSTO if i < len(landmarks)]
    pts_rosto = landmarks[idx_rosto]
    alpha_rosto = mascara_suave((h, w), pts_rosto, fade=FADE_BORDA)

    # ── 2. Máscara do cabelo (topo acima da testa) para apagar
    y_testa = pts_rosto[:, 1].min()
    mascara_cabelo = np.zeros((h, w), dtype=np.uint8)
    # Apaga tudo acima da linha da testa
    mascara_cabelo[:y_testa, :] = 255
    mascara_cabelo = cv2.GaussianBlur(
        mascara_cabelo,
        (FADE_BORDA * 2 + 1, FADE_BORDA * 2 + 1),
        FADE_BORDA
    )

    # ── 3. Máscaras das regiões faciais a apagar (olhos, nariz, boca, sobrancelhas)
    mascara_detalhes = np.zeros((h, w), dtype=np.uint8)
    for nome, indices in REGIOES_APAGAR.items():
        idx_validos = [i for i in indices if i < len(landmarks)]
        if len(idx_validos) < 3:
            continue
        pts = landmarks[idx_validos]

        # Expande um pouco a região para garantir que some tudo
        expansao = {
            "olho_esq": 18, "olho_dir": 18,
            "sobrancelha_esq": 14, "sobrancelha_dir": 14,
            "nariz": 12, "boca": 16,
        }.get(nome, 12)

        m = mascara_suave((h, w), pts, fade=12, expandir=expansao)
        mascara_detalhes = np.maximum(mascara_detalhes, m)

    # ── 4. Alpha final:
    # oval do rosto - cabelo - detalhes faciais
    alpha = alpha_rosto.astype(np.int32)
    alpha = alpha - mascara_cabelo.astype(np.int32)
    alpha = alpha - mascara_detalhes.astype(np.int32)
    alpha = np.clip(alpha, 0, 255).astype(np.uint8)

    # ── 5. Monta RGBA
    rgb     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = Image.fromarray(rgb, "RGB")
    img_rgb = img_rgb.resize(TAMANHO_SAIDA, Image.LANCZOS)

    alpha_pil = Image.fromarray(alpha, "L")
    alpha_pil = alpha_pil.resize(TAMANHO_SAIDA, Image.LANCZOS)

    resultado = img_rgb.convert("RGBA")
    resultado.putalpha(alpha_pil)

    return resultado


# ─────────────────────────────────────────
# LIMPAR E CRIAR PASTAS
# ─────────────────────────────────────────

def limpar_pastas():
    print("🗑  Limpando rostos base antigos...")
    for pasta in PASTAS_SAIDA:
        os.makedirs(pasta, exist_ok=True)
        arquivos = (glob.glob(os.path.join(pasta, "*.png")) +
                    glob.glob(os.path.join(pasta, "*.jpg")))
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
        print("   Execute baixar_100k_faces.py primeiro.")
        return

    limpar_pastas()

    print(f"🎭 Extraindo rostos base de {len(fotos)} fotos...")
    print()

    sucesso = 0
    falhas  = 0

    for i, caminho in enumerate(fotos):
        img_bgr = cv2.imread(caminho)
        if img_bgr is None:
            print(f"  ⚠️  {i+1:03d} — erro ao ler")
            falhas += 1
            continue

        landmarks = detectar_landmarks(img_bgr)
        if landmarks is None:
            print(f"  ⚠️  {i+1:03d} — nenhum rosto detectado")
            falhas += 1
            continue

        resultado = extrair_rosto_base(img_bgr, landmarks)
        if resultado is None:
            falhas += 1
            continue

        # Detecta landmarks na imagem ORIGINAL (antes de apagar detalhes)
        h_orig, w_orig = img_bgr.shape[:2]
        pontos_json = {}
        for nome_lm, idx in {"olho_esq": 33, "olho_dir": 263, "nariz": 4, "boca": 14, "testa": 10}.items():
            if idx < len(landmarks):
                lm = landmarks[idx]
                pontos_json[nome_lm] = [int(lm[0]), int(lm[1])]

        # Salva em masculino e feminino
        for pasta in PASTAS_SAIDA:
            nome_png  = os.path.join(pasta, f"rosto_{i:03d}.png")
            nome_json = os.path.join(pasta, f"rosto_{i:03d}_landmarks.json")
            resultado.save(nome_png)
            with open(nome_json, "w") as jf:
                json.dump({
                    "width":  w_orig,
                    "height": h_orig,
                    "pontos": pontos_json
                }, jf)

        print(f"  ✅ {i+1:03d}/{len(fotos)} — rosto_{i:03d}.png")
        sucesso += 1

    print()
    print("═" * 50)
    print(f"✅ Rostos base extraídos: {sucesso}")
    if falhas:
        print(f"⚠️  Falhas: {falhas}")
    print()
    print("Próximo passo:")
    print("  py -3.11 main.py")


if __name__ == "__main__":
    processar()
    face_mesh.close()