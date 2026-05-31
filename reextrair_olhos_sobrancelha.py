"""
reextrair_olhos_sobrancelha.py
================================
Reextrai APENAS olhos e sobrancelhas com máscara elíptica,
eliminando o contorno em losango do convexHull.
Mantém nariz, boca e cabelo intactos.

Como usar:
    py -3.11 reextrair_olhos_sobrancelha.py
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
FADE_BORDA    = 14

PASTAS_SAIDA = [
    "componentes/masculino",
    "componentes/feminino",
]

# ─────────────────────────────────────────
# ÍNDICES MEDIAPIPE
# ─────────────────────────────────────────

# Pontos-chave para calcular o BBOX (não para a máscara)
PONTOS_OLHO_ESQ  = [33, 133, 159, 145]   # esq, dir, cima, baixo
PONTOS_OLHO_DIR  = [362, 263, 386, 374]
PONTOS_SOB_ESQ   = [46, 107, 52, 66]     # esq, dir, cima, baixo
PONTOS_SOB_DIR   = [276, 336, 282, 296]

# Margem extra ao redor do bbox (proporcional)
MARGEM_OLHOS     = 0.55   # 55% de cada lado
MARGEM_SOBRANC   = 0.50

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


def bbox_pontos(landmarks, indices, h, w, margem_h=0.5, margem_v=0.4):
    """Calcula bounding box com margem horizontal e vertical separadas."""
    pts   = landmarks[indices]
    xmin  = pts[:, 0].min()
    xmax  = pts[:, 0].max()
    ymin  = pts[:, 1].min()
    ymax  = pts[:, 1].max()
    bw    = xmax - xmin
    bh    = ymax - ymin
    mx    = int(bw * margem_h)
    my    = int(bh * margem_v)
    x1    = max(0, xmin - mx)
    y1    = max(0, ymin - my)
    x2    = min(w, xmax + mx)
    y2    = min(h, ymax + my)
    return x1, y1, x2, y2


def mascara_eliptica(shape, fade=FADE_BORDA):
    """
    Cria máscara elíptica suave que cobre ~80% da imagem.
    Muito melhor que convexHull para olhos/sobrancelhas.
    """
    h, w   = shape[:2]
    mascara = np.zeros((h, w), dtype=np.uint8)

    # Elipse que cobre quase toda a imagem (bordas somem no blur)
    cx, cy = w // 2, h // 2
    ax     = int(w * 0.48)   # quase toda a largura
    ay     = int(h * 0.46)   # quase toda a altura
    cv2.ellipse(mascara, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)

    # Blur suave só para dissolver as bordas
    mascara = cv2.GaussianBlur(
        mascara,
        (fade * 2 + 1, fade * 2 + 1),
        fade
    )
    return mascara


def extrair_regiao_eliptica(img_bgr, x1, y1, x2, y2):
    """Recorta região e aplica máscara elíptica com fundo transparente."""
    recorte = img_bgr[y1:y2, x1:x2].copy()
    if recorte.size == 0:
        return None

    alpha   = mascara_eliptica(recorte.shape)
    rgb     = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
    img_rgb = Image.fromarray(rgb, "RGB")
    img_rgb.thumbnail((TAMANHO_SAIDA, TAMANHO_SAIDA), Image.LANCZOS)

    alpha_pil = Image.fromarray(alpha, "L")
    alpha_pil = alpha_pil.resize(img_rgb.size, Image.LANCZOS)

    resultado = img_rgb.convert("RGBA")
    resultado.putalpha(alpha_pil)
    return resultado


def extrair_olhos_juntos(img_bgr, landmarks):
    """
    Extrai os DOIS olhos juntos em uma única imagem horizontal.
    Usa bbox que vai do olho esquerdo até o direito.
    """
    h, w = img_bgr.shape[:2]

    # Pega extremos dos dois olhos juntos
    todos = PONTOS_OLHO_ESQ + PONTOS_OLHO_DIR
    todos = [i for i in todos if i < len(landmarks)]
    pts   = landmarks[todos]

    xmin  = pts[:, 0].min()
    xmax  = pts[:, 0].max()
    ymin  = pts[:, 1].min()
    ymax  = pts[:, 1].max()

    bw = xmax - xmin
    bh = ymax - ymin

    # Margem horizontal generosa, vertical menor
    mx = int(bw * 0.18)
    my = int(bh * 1.20)

    x1 = max(0, xmin - mx)
    y1 = max(0, ymin - my)
    x2 = min(w, xmax + mx)
    y2 = min(h, ymax + my)

    return extrair_regiao_eliptica(img_bgr, x1, y1, x2, y2)


def extrair_sobrancelhas_juntas(img_bgr, landmarks):
    """
    Extrai as DUAS sobrancelhas juntas em uma única imagem horizontal.
    Bbox estreito verticalmente para não pegar os olhos.
    """
    h, w = img_bgr.shape[:2]

    todos = PONTOS_SOB_ESQ + PONTOS_SOB_DIR
    todos = [i for i in todos if i < len(landmarks)]
    pts   = landmarks[todos]

    xmin  = pts[:, 0].min()
    xmax  = pts[:, 0].max()
    ymin  = pts[:, 1].min()
    ymax  = pts[:, 1].max()

    bw = xmax - xmin
    bh = ymax - ymin

    # Margem horizontal pequena, vertical bem controlada
    # Sobe pouco acima da sobrancelha, desce pouco abaixo
    mx    = int(bw * 0.08)
    my_up = int(bh * 1.2)    # margem acima (pega testa)
    my_dn = int(bh * 0.8)    # margem abaixo (não chega nos olhos)

    x1 = max(0, xmin - mx)
    y1 = max(0, ymin - my_up)
    x2 = min(w, xmax + mx)
    y2 = min(h, ymax + my_dn)

    return extrair_regiao_eliptica(img_bgr, x1, y1, x2, y2)


# ─────────────────────────────────────────
# LIMPAR PASTAS
# ─────────────────────────────────────────

def limpar(partes):
    print("🗑  Limpando componentes antigos...")
    for pasta_base in PASTAS_SAIDA:
        for parte in partes:
            pasta    = os.path.join(pasta_base, parte)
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
        return

    limpar(["olhos", "sobrancelha"])

    print(f"👁  Extraindo olhos e sobrancelhas de {len(fotos)} fotos...")
    print()

    cont_olhos = cont_sob = falhas = 0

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

        sucesso = []

        # Olhos
        olhos = extrair_olhos_juntos(img_bgr, landmarks)
        if olhos:
            for pasta_base in PASTAS_SAIDA:
                nome = os.path.join(pasta_base, "olhos", f"olhos_{i:03d}.png")
                olhos.save(nome)
            cont_olhos += 1
            sucesso.append("olhos")

        # Sobrancelhas
        sob = extrair_sobrancelhas_juntas(img_bgr, landmarks)
        if sob:
            for pasta_base in PASTAS_SAIDA:
                nome = os.path.join(pasta_base, "sobrancelha", f"sobrancelha_{i:03d}.png")
                sob.save(nome)
            cont_sob += 1
            sucesso.append("sobrancelha")

        status = "✅" if len(sucesso) == 2 else "⚡"
        print(f"  {status} {i+1:03d}/{len(fotos)} → {', '.join(sucesso)}")

    print()
    print("═" * 50)
    print(f"✅ Olhos:        {cont_olhos}")
    print(f"✅ Sobrancelhas: {cont_sob}")
    if falhas:
        print(f"⚠️  Falhas:      {falhas}")
    print()
    print("Próximo passo:")
    print("  py -3.11 main.py")


if __name__ == "__main__":
    processar()
    face_mesh.close()