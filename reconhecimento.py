"""
reconhecimento.py — Módulo de Reconhecimento Facial
=====================================================
Etapas 3, 5 e 6 do Projeto A3 — Computação Gráfica e Realidade Virtual

Base: LFW (lfw-deepfunneled)
Estrutura esperada:
    lfw-deepfunneled/
        lfw-deepfunneled/
            George_W_Bush/
                George_W_Bush_0001.jpg
                ...
            Arnold_Schwarzenegger/
                ...

Fluxo:
    1. Pré-processamento (escala de cinza, Haar Cascade, normalização)
    2. Extração de características (LBPH)
    3. Comparação com base LFW
    4. Retorna top 5 com nome e % de similaridade
"""

import os
import glob
import cv2
import numpy as np
from PIL import Image

# ─────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
LFW_DIR    = os.path.join(BASE_DIR, "lfw-deepfunneled")
FACE_SIZE  = (100, 100)
MAX_PESSOAS = 500   # limita pessoas carregadas (cada pessoa pode ter várias fotos)

HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ─────────────────────────────────────────
# ETAPA 3 — PRÉ-PROCESSAMENTO
# ─────────────────────────────────────────

def preprocessar(img_pil: Image.Image) -> np.ndarray:
    """
    Converte PIL → escala de cinza → Haar Cascade → normaliza 100x100.
    Fallback para imagem inteira se nenhuma face for detectada.
    """
    img_bgr = cv2.cvtColor(np.array(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray    = cv2.equalizeHist(gray)

    detector = cv2.CascadeClassifier(HAAR_PATH)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        gray = gray[y:y+h, x:x+w]

    face = cv2.resize(gray, FACE_SIZE)
    face = cv2.normalize(face, None, 0, 255, cv2.NORM_MINMAX)
    return face


# ─────────────────────────────────────────
# ETAPA 4+5 — CARREGAR LFW E TREINAR LBPH
# ─────────────────────────────────────────

def carregar_database():
    """
    Lê subpastas da LFW (cada subpasta = uma pessoa), pré-processa
    as fotos e treina o reconhecedor LBPH.

    Retorna:
        reconhecedor : LBPHFaceRecognizer treinado
        nomes_db     : dict {label_int: nome_pessoa}
        fotos_db     : dict {label_int: [caminhos das fotos]}
    """
    if not os.path.isdir(LFW_DIR):
        raise FileNotFoundError(
            f"Pasta LFW não encontrada em '{LFW_DIR}'.\n"
            "Extraia o lfw-deepfunneled.tgz na pasta do projeto."
        )

    pessoas = sorted([
        d for d in os.listdir(LFW_DIR)
        if os.path.isdir(os.path.join(LFW_DIR, d))
    ])[:MAX_PESSOAS]

    print(f"[reconhecimento] Carregando {len(pessoas)} pessoas da LFW...")

    faces    = []
    labels   = []
    nomes_db = {}   # label → nome
    fotos_db = {}   # label → lista de caminhos

    for label, pessoa in enumerate(pessoas):
        pasta  = os.path.join(LFW_DIR, pessoa)
        fotos  = sorted(glob.glob(os.path.join(pasta, "*.jpg")))
        if not fotos:
            continue

        nomes_db[label] = pessoa
        fotos_db[label] = fotos

        for caminho in fotos:
            try:
                img  = Image.open(caminho).convert("RGB")
                face = preprocessar(img)
                faces.append(face)
                labels.append(label)
            except Exception as e:
                print(f"[AVISO] {caminho}: {e}")

    if not faces:
        raise RuntimeError("Nenhuma face válida encontrada na base LFW.")

    print(f"[reconhecimento] {len(faces)} fotos | {len(nomes_db)} pessoas. Treinando LBPH...")

    reconhecedor = cv2.face.LBPHFaceRecognizer_create(
        radius=1, neighbors=8, grid_x=8, grid_y=8
    )
    reconhecedor.train(faces, np.array(labels))

    print("[reconhecimento] Treinamento concluído.")
    return reconhecedor, nomes_db, fotos_db


# ─────────────────────────────────────────
# ETAPA 6 — RECONHECIMENTO (TOP 5)
# ─────────────────────────────────────────

def buscar_similares(
    retrato_pil: Image.Image,
    reconhecedor,
    nomes_db: dict,
    fotos_db: dict = None,
    top_n: int = 5,
) -> list:
    """
    Compara o retrato falado com a base LFW e retorna os top_n
    suspeitos mais parecidos.

    Retorna lista de dicts:
        [{"nome": str, "similaridade": float, "foto": str|None}, ...]
    """
    face_retrato = preprocessar(retrato_pil)

    # Extrai histograma do retrato (vetor 1D)
    hist_retrato = _histograma_lbph(face_retrato).flatten()

    # Coleta histogramas internos do LBPH por label
    histogramas_por_label = {}
    hist_list  = reconhecedor.getHistograms()
    label_list = reconhecedor.getLabels().flatten()

    for hist, lbl in zip(hist_list, label_list):
        lbl = int(lbl)
        h   = np.array(hist).flatten().astype(np.float32)
        if lbl not in histogramas_por_label:
            histogramas_por_label[lbl] = []
        histogramas_por_label[lbl].append(h)

    # Histograma médio por pessoa (garante mesmo tamanho via resize)
    n = len(hist_retrato)
    hist_medios = {}
    for lbl, hists in histogramas_por_label.items():
        medio = np.mean(hists, axis=0).flatten().astype(np.float32)
        # Redimensiona se tamanho diferir (segurança extra)
        if len(medio) != n:
            medio = np.interp(
                np.linspace(0, 1, n),
                np.linspace(0, 1, len(medio)),
                medio
            ).astype(np.float32)
        hist_medios[lbl] = medio

    # Compara usando distância euclidiana (evita problema de shape do compareHist)
    resultados = []
    for lbl, hist_db in hist_medios.items():
        dist = float(np.linalg.norm(hist_retrato - hist_db))
        resultados.append((lbl, dist))

    # Ordena por menor distância (mais parecido primeiro)
    resultados.sort(key=lambda x: x[1])
    top = resultados[:top_n]

    # Normaliza distâncias para ranking relativo (0–100%)
    dists = [d for _, d in top]
    d_min, d_max = min(dists), max(dists)
    intervalo = d_max - d_min if d_max > d_min else 1.0

    saida = []
    for lbl, dist in top:
        # Invertido: menor distância = maior similaridade
        sim  = round(100.0 * (1.0 - (dist - d_min) / intervalo), 1)
        nome = nomes_db.get(lbl, f"ID_{lbl}")

        # Pega a primeira foto disponível
        foto = None
        if fotos_db and lbl in fotos_db and fotos_db[lbl]:
            foto = fotos_db[lbl][0]

        saida.append({"nome": nome, "similaridade": sim, "foto": foto})

    print(f"[reconhecimento] Top {top_n}: {[(r['nome'], r['similaridade']) for r in saida]}")
    return saida


# ─────────────────────────────────────────
# EXTRAÇÃO DE HISTOGRAMA LBP
# ─────────────────────────────────────────

def _histograma_lbph(face_gray: np.ndarray) -> np.ndarray:
    """Extrai histograma LBP concatenado por célula (replica cálculo do OpenCV)."""
    radius = 1; neighbors = 8; grid_x = 8; grid_y = 8
    h, w   = face_gray.shape
    lbp    = np.zeros_like(face_gray, dtype=np.uint8)

    for n in range(neighbors):
        angle   = 2.0 * np.pi * n / neighbors
        dx, dy  = radius * np.cos(angle), -radius * np.sin(angle)
        x1, y1  = int(np.floor(dx)), int(np.floor(dy))
        x2, y2  = x1 + 1, y1 + 1
        tx, ty  = dx - x1, dy - y1
        w1 = (1-tx)*(1-ty); w2 = tx*(1-ty)
        w3 = (1-tx)*ty;     w4 = tx*ty

        f = face_gray.astype(np.float32)
        viz = (w1 * np.roll(np.roll(f, y1, 0), x1, 1) +
               w2 * np.roll(np.roll(f, y1, 0), x2, 1) +
               w3 * np.roll(np.roll(f, y2, 0), x1, 1) +
               w4 * np.roll(np.roll(f, y2, 0), x2, 1))
        lbp += ((viz >= f) * (1 << n)).astype(np.uint8)

    cell_h = h // grid_y
    cell_w = w // grid_x
    hists  = []
    for gy in range(grid_y):
        for gx in range(grid_x):
            cell = lbp[gy*cell_h:(gy+1)*cell_h, gx*cell_w:(gx+1)*cell_w]
            hist = cv2.calcHist([cell], [0], None, [256], [0, 256])
            cv2.normalize(hist, hist)
            hists.append(hist)

    return np.concatenate(hists).flatten().astype(np.float32)


# ─────────────────────────────────────────
# TESTE RÁPIDO
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("=== Teste reconhecimento.py (LFW) ===\n")
    rec, nomes, fotos = carregar_database()
    print(f"Base: {len(nomes)} pessoas\n")

    # Testa com a primeira foto da primeira pessoa
    primeira_pessoa = list(fotos.values())[0][0]
    img_teste = Image.open(primeira_pessoa).convert("RGB")
    print(f"Testando com: {os.path.basename(primeira_pessoa)}\n")

    top5 = buscar_similares(img_teste, rec, nomes, fotos)
    print("\n--- TOP 5 ---")
    for i, r in enumerate(top5, 1):
        barra = "█" * int(r["similaridade"] / 5)
        print(f"  #{i}  {r['nome']:<35}  {r['similaridade']:5.1f}%  {barra}")