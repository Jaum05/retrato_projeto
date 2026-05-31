"""
baixar_100k_faces.py
=====================
Baixa rostos sintéticos frontais do site 100k-faces.
Esses rostos são gerados por IA (StyleGAN), sempre frontais
e com iluminação uniforme — ideais para extrair componentes limpos.

Como usar:
    py -3.11 baixar_100k_faces.py

Resultado:
    Pasta "rostos_100k/" com os JPGs baixados.
    Depois rode: py -3.11 extrair_componentes_100k.py
"""

import requests
import os
import time

# ─────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────

PASTA      = "rostos_100k"
QTD        = 80       # quantidade de rostos a baixar
ESPERA     = 0.6      # segundos entre cada request (respeita rate limit)
TIMEOUT    = 12       # segundos de timeout por request

os.makedirs(PASTA, exist_ok=True)

# ─────────────────────────────────────────
# FONTES (tenta cada uma em ordem)
# ─────────────────────────────────────────

# O site 100k-faces às vezes fica instável.
# Temos duas fontes alternativas para garantir o download.

def baixar_de_thispersondoesnotexist(indice):
    """
    Gera um rosto aleatório do thispersondoesnotexist.com
    Cada acesso retorna um rosto diferente gerado por StyleGAN.
    """
    url  = "https://thispersondoesnotexist.com"
    resp = requests.get(url, timeout=TIMEOUT, headers={
        "User-Agent": "Mozilla/5.0"
    })
    if resp.status_code == 200 and len(resp.content) > 10_000:
        return resp.content
    return None


def baixar_de_100k_faces(indice):
    """
    Tenta baixar do 100k-faces via API JSON.
    """
    try:
        resp = requests.get(
            "https://100k-faces.glitch.me/random-image",
            timeout=TIMEOUT
        )
        url_img = resp.json().get("url", "")
        if not url_img:
            return None
        img = requests.get(url_img, timeout=TIMEOUT).content
        if len(img) > 5_000:
            return img
    except Exception:
        pass
    return None


# ─────────────────────────────────────────
# DOWNLOAD
# ─────────────────────────────────────────

print(f"🚀 Baixando {QTD} rostos sintéticos...")
print(f"📁 Salvando em: {os.path.abspath(PASTA)}/")
print()

sucesso = 0
falha   = 0

for i in range(QTD):
    nome_arquivo = os.path.join(PASTA, f"rosto_{i:03d}.jpg")

    # Pula se já existe (permite retomar download interrompido)
    if os.path.exists(nome_arquivo):
        print(f"  ⏭️  {i+1:03d}/{QTD} — já existe, pulando")
        sucesso += 1
        continue

    conteudo = None

    # Tenta thispersondoesnotexist primeiro (mais estável)
    try:
        conteudo = baixar_de_thispersondoesnotexist(i)
    except Exception as e:
        pass

    # Se falhou, tenta 100k-faces
    if not conteudo:
        try:
            conteudo = baixar_de_100k_faces(i)
        except Exception as e:
            pass

    if conteudo:
        with open(nome_arquivo, "wb") as f:
            f.write(conteudo)
        tamanho_kb = len(conteudo) // 1024
        print(f"  ✅ {i+1:03d}/{QTD} — rosto_{i:03d}.jpg ({tamanho_kb} KB)")
        sucesso += 1
    else:
        print(f"  ❌ {i+1:03d}/{QTD} — falhou nas duas fontes")
        falha += 1

    time.sleep(ESPERA)

# ─────────────────────────────────────────
# RESULTADO
# ─────────────────────────────────────────

print()
print("═" * 50)
print(f"✅ Baixados com sucesso: {sucesso}/{QTD}")
if falha:
    print(f"❌ Falhas:              {falha}/{QTD}")
print()

if sucesso >= 20:
    print("👍 Rostos suficientes para extrair componentes!")
    print()
    print("Próximo passo:")
    print("  py -3.11 extrair_componentes_100k.py")
else:
    print("⚠️  Poucos rostos baixados. Verifique sua conexão e tente novamente.")
    print("   O script retoma de onde parou automaticamente.")