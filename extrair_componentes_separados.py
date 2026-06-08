"""
extrair_componentes_separado.py
================================
Extrai componentes faciais (olhos, nariz, boca, sobrancelha, cabelo)
separando corretamente por gênero.

Lê as listas geradas pelo classificar_genero_e_separar.py:
    rostos_masculino.txt
    rostos_feminino.txt

Salva cada componente APENAS na pasta do gênero correto:
    componentes/masculino/<parte>/
    componentes/feminino/<parte>/

Também extrai os rostos base separados por gênero em:
    faces/masculino/
    faces/feminino/

Como usar:
    py -3.11 extrair_componentes_separado.py
"""

import os
import glob
import json
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp

# ─────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────

LISTA_MASCULINO  = "rostos_masculino.txt"
LISTA_FEMININO   = "rostos_feminino.txt"

TAMANHO_SAIDA    = 256
TAMANHO_ROSTO    = (600, 600)
FADE_BORDA       = 18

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

CONTORNO_ROSTO = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
]

REGIOES_APAGAR = {
    "olho_esq":        [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "olho_dir":        [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
    "sobrancelha_esq": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    "sobrancelha_dir": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    "nariz":           [1, 2, 3, 4, 5, 6, 44, 45, 220, 115, 48, 274, 275, 440, 344, 278, 294, 19, 125],
    "boca":            [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                        375, 321, 405, 314, 17, 84, 181, 91, 146,
                        76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306],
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
# FUNÇÕES AUXILIARES
# ─────────────────────────────────────────

def ler_lista(arquivo):
    if not os.path.exists(arquivo):
        return []
    with open(arquivo, "r", encoding="utf-8") as f:
        return [linha.strip() for linha in f if linha.strip()]


def preparar_pastas(genero):
    """Limpa e recria as pastas de componentes e faces para o gênero."""
    pastas = []
    for parte in PARTES:
        pasta = os.path.join("componentes", genero, parte)
        os.makedirs(pasta, exist_ok=True)
        arquivos = glob.glob(os.path.join(pasta, "*.png"))
        for arq in arquivos:
            os.remove(arq)
        pastas.append(pasta)

    pasta_faces = os.path.join("faces", genero)
    os.makedirs(pasta_faces, exist_ok=True)
    for arq in glob.glob(os.path.join(pasta_faces, "*.png")) + \
               glob.glob(os.path.join(pasta_faces, "*.json")):
        os.remove(arq)

    total = sum(
        len(glob.glob(os.path.join("componentes", genero, p, "*.png")))
        for p in PARTES
    )
    print(f"   ✅ Pastas de '{genero}' limpas")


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


def criar_mascara_suave(shape, pontos, fade=FADE_BORDA, expandir=0):
    h, w    = shape[:2]
    mascara = np.zeros((h, w), dtype=np.uint8)
    hull    = cv2.convexHull(pontos)
    cv2.fillConvexPoly(mascara, hull, 255)
    if expandir > 0:
        mascara = cv2.dilate(mascara, np.ones((expandir, expandir), np.uint8))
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


# ─────────────────────────────────────────
# EXTRAÇÃO DE COMPONENTES
# ─────────────────────────────────────────

def extrair_componente(img_bgr, landmarks, regiao, margem_pct):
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

    recorte    = img_bgr[y1:y2, x1:x2].copy()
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
# EXTRAÇÃO DO ROSTO BASE
# ─────────────────────────────────────────

def extrair_rosto_base(img_bgr, landmarks):
    h, w = img_bgr.shape[:2]

    idx_rosto   = [i for i in CONTORNO_ROSTO if i < len(landmarks)]
    pts_rosto   = landmarks[idx_rosto]
    alpha_rosto = criar_mascara_suave((h, w), pts_rosto, fade=FADE_BORDA)

    y_testa         = pts_rosto[:, 1].min()
    mascara_cabelo  = np.zeros((h, w), dtype=np.uint8)
    mascara_cabelo[:y_testa, :] = 255
    mascara_cabelo  = cv2.GaussianBlur(
        mascara_cabelo,
        (FADE_BORDA * 2 + 1, FADE_BORDA * 2 + 1),
        FADE_BORDA
    )

    mascara_detalhes = np.zeros((h, w), dtype=np.uint8)
    expansoes = {
        "olho_esq": 18, "olho_dir": 18,
        "sobrancelha_esq": 14, "sobrancelha_dir": 14,
        "nariz": 12, "boca": 16,
    }
    for nome, indices in REGIOES_APAGAR.items():
        idx_validos = [i for i in indices if i < len(landmarks)]
        if len(idx_validos) < 3:
            continue
        pts = landmarks[idx_validos]
        m   = criar_mascara_suave((h, w), pts, fade=12, expandir=expansoes.get(nome, 12))
        mascara_detalhes = np.maximum(mascara_detalhes, m)

    alpha = alpha_rosto.astype(np.int32)
    alpha = np.clip(alpha - mascara_cabelo.astype(np.int32) - mascara_detalhes.astype(np.int32), 0, 255).astype(np.uint8)

    rgb       = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_pil   = Image.fromarray(rgb, "RGB").resize(TAMANHO_ROSTO, Image.LANCZOS)
    alpha_pil = Image.fromarray(alpha, "L").resize(TAMANHO_ROSTO, Image.LANCZOS)
    resultado = img_pil.convert("RGBA")
    resultado.putalpha(alpha_pil)
    return resultado


# ─────────────────────────────────────────
# PROCESSAR UM GÊNERO
# ─────────────────────────────────────────

def processar_genero(fotos, genero):
    if not fotos:
        print(f"  ⚠️  Nenhuma foto para '{genero}'")
        return

    print(f"\n{'═'*55}")
    print(f"  {'♂' if genero == 'masculino' else '♀'}  Processando {len(fotos)} rostos — {genero.upper()}")
    print(f"{'═'*55}\n")

    contadores = {r: 0 for r in REGIOES}
    falhas     = 0

    for i, caminho in enumerate(fotos):
        img_bgr = cv2.imread(caminho)
        if img_bgr is None:
            print(f"  ⚠️  {i+1:03d} — erro ao ler: {caminho}")
            falhas += 1
            continue

        landmarks = detectar_landmarks(img_bgr)
        if landmarks is None:
            print(f"  ⚠️  {i+1:03d} — nenhum rosto: {os.path.basename(caminho)}")
            falhas += 1
            continue

        # ── Componentes
        sucesso = []
        for regiao, margem in MARGEM.items():
            componente = extrair_componente(img_bgr, landmarks, regiao, margem)
            if componente is None:
                continue
            nome = os.path.join("componentes", genero, regiao, f"{regiao}_{i:04d}.png")
            componente.save(nome)
            contadores[regiao] += 1
            sucesso.append(regiao)

        # ── Rosto base
        rosto_base = extrair_rosto_base(img_bgr, landmarks)
        pasta_face = os.path.join("faces", genero)
        nome_png   = os.path.join(pasta_face, f"rosto_{i:04d}.png")
        nome_json  = os.path.join(pasta_face, f"rosto_{i:04d}_landmarks.json")
        rosto_base.save(nome_png)

        h_orig, w_orig = img_bgr.shape[:2]
        pontos_json = {}
        for nome_lm, idx in {"olho_esq": 33, "olho_dir": 263, "nariz": 4, "boca": 14, "testa": 10}.items():
            if idx < len(landmarks):
                pontos_json[nome_lm] = [int(landmarks[idx][0]), int(landmarks[idx][1])]
        with open(nome_json, "w") as jf:
            json.dump({"width": w_orig, "height": h_orig, "pontos": pontos_json}, jf)

        status = "✅" if len(sucesso) == len(REGIOES) else "⚡"
        print(f"  {status} {i+1:04d}/{len(fotos)} — {os.path.basename(caminho)} → {', '.join(sucesso)}")

    # ── Resumo do gênero
    print()
    print(f"  📊 Resumo — {genero}:")
    for regiao, total in contadores.items():
        print(f"     {regiao:<15} {total} componentes")
    if falhas:
        print(f"     ⚠️  Falhas: {falhas}")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    # ── Verifica listas
    if not os.path.exists(LISTA_MASCULINO) or not os.path.exists(LISTA_FEMININO):
        print("❌ Listas de gênero não encontradas!")
        print(f"   Esperado: {LISTA_MASCULINO} e {LISTA_FEMININO}")
        print("   Execute primeiro: py -3.11 classificar_genero_e_separar.py")
        return

    fotos_masc = ler_lista(LISTA_MASCULINO)
    fotos_fem  = ler_lista(LISTA_FEMININO)

    print(f"📋 Listas carregadas:")
    print(f"   ♂  Masculino: {len(fotos_masc)} rostos")
    print(f"   ♀  Feminino:  {len(fotos_fem)} rostos")
    print()

    # ── Limpa e prepara pastas
    print("🗑  Preparando pastas...")
    preparar_pastas("masculino")
    preparar_pastas("feminino")
    print()

    # ── Processa cada gênero separadamente
    processar_genero(fotos_masc, "masculino")
    processar_genero(fotos_fem,  "feminino")

    # ── Resumo final
    print()
    print("═" * 55)
    print("✅ Extração separada por gênero concluída!")
    print()
    print("  Componentes salvos em:")
    print("    componentes/masculino/<parte>/")
    print("    componentes/feminino/<parte>/")
    print()
    print("  Rostos base salvos em:")
    print("    faces/masculino/")
    print("    faces/feminino/")
    print()
    print("Próximo passo:")
    print("  py -3.11 main.py")


if __name__ == "__main__":
    main()
    face_mesh.close()