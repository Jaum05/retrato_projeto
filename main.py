"""
main.py — Retrato Falado
=========================
Interface com setas para navegar entre componentes.
Posicionamento automático por landmarks + drag & resize manual.

Execução:
    py -3.11 main.py
"""

import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFilter
import os
import glob
import cv2
import numpy as np
import mediapipe as mp

# ─────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────

CANVAS_W   = 550
CANVAS_H   = 600
OUTPUT_DIR = "retratos_gerados"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PARTES_ORDEM = ["rosto", "cabelo", "sobrancelha", "olhos", "nariz", "boca"]

NOMES_DISPLAY = {
    "rosto":       "Rosto Base",
    "cabelo":      "Cabelo",
    "sobrancelha": "Sobrancelhas",
    "olhos":       "Olhos",
    "nariz":       "Nariz",
    "boca":        "Boca",
}

# Fatores de escala em relação à distância entre olhos
FATORES_ESCALA = {
    "cabelo":      None,   # largura total do canvas
    "sobrancelha": 1.7,
    "olhos":       1.6,
    "nariz":       0.9,
    "boca":        1.2,
}

# ─────────────────────────────────────────
# COLOR TRANSFER
# ─────────────────────────────────────────

def color_transfer(componente_pil, rosto_pil):
    """
    Ajusta o tom de cor do componente para combinar com o rosto base.
    Usa transferência de estatísticas LAB (Reinhard et al.).
    Preserva o canal alpha original do componente.
    """
    # Separa alpha do componente
    comp_rgba = componente_pil.convert("RGBA")
    r, g, b, alpha = comp_rgba.split()
    comp_rgb  = Image.merge("RGB", (r, g, b))

    # Pega só pixels visíveis do rosto base (ignora transparência)
    rosto_rgb = rosto_pil.convert("RGB")

    # Converte para LAB via numpy/cv2
    comp_bgr  = cv2.cvtColor(np.array(comp_rgb),  cv2.COLOR_RGB2BGR)
    rosto_bgr = cv2.cvtColor(np.array(rosto_rgb), cv2.COLOR_RGB2BGR)

    comp_lab  = cv2.cvtColor(comp_bgr,  cv2.COLOR_BGR2LAB).astype(np.float32)
    rosto_lab = cv2.cvtColor(rosto_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Usa alpha do componente para calcular estatísticas só nos pixels visíveis
    alpha_np = np.array(alpha).astype(np.float32) / 255.0
    mascara  = alpha_np > 0.1   # pixels com alguma opacidade

    if mascara.sum() < 10:
        return componente_pil   # fallback: retorna original

    resultado = comp_lab.copy()

    for canal in range(3):
        # Estatísticas do componente (só pixels visíveis)
        pixels_comp  = comp_lab[:, :, canal][mascara]
        mean_comp    = pixels_comp.mean()
        std_comp     = pixels_comp.std() + 1e-6

        # Estatísticas do rosto base (região central — área de pele)
        h, w         = rosto_lab.shape[:2]
        cx, cy       = w // 2, h // 2
        margem_x     = w // 4
        margem_y     = h // 4
        regiao_rosto = rosto_lab[cy-margem_y:cy+margem_y,
                                  cx-margem_x:cx+margem_x, canal]
        mean_rosto   = regiao_rosto.mean()
        std_rosto    = regiao_rosto.std() + 1e-6

        # Transfere estatísticas
        resultado[:, :, canal] = (
            (comp_lab[:, :, canal] - mean_comp) *
            (std_rosto / std_comp) + mean_rosto
        )

    # Clip para range válido LAB
    resultado[:, :, 0] = np.clip(resultado[:, :, 0], 0,   255)
    resultado[:, :, 1] = np.clip(resultado[:, :, 1], 0,   255)
    resultado[:, :, 2] = np.clip(resultado[:, :, 2], 0,   255)

    # Converte de volta para RGB
    resultado_bgr = cv2.cvtColor(resultado.astype(np.uint8), cv2.COLOR_LAB2BGR)
    resultado_rgb = cv2.cvtColor(resultado_bgr, cv2.COLOR_BGR2RGB)
    resultado_pil = Image.fromarray(resultado_rgb, "RGB").convert("RGBA")

    # Restaura alpha original
    resultado_pil.putalpha(alpha)
    return resultado_pil


# ─────────────────────────────────────────
# MEDIAPIPE
# ─────────────────────────────────────────

face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
)

LM = {
    "olho_esq": 33,
    "olho_dir": 263,
    "nariz":    4,
    "boca":     14,
    "testa":    10,
}

def detectar_landmarks(img_pil):
    """Detecta landmarks faciais e retorna dicionário de pontos."""
    img_rgb = np.array(img_pil.convert("RGB"))
    results = face_mesh.process(img_rgb)
    if not results.multi_face_landmarks:
        return None
    face = results.multi_face_landmarks[0]
    w, h = img_pil.size
    pts  = {}
    for nome, idx in LM.items():
        lm = face.landmark[idx]
        pts[nome] = (int(lm.x * w), int(lm.y * h))
    return pts

# ─────────────────────────────────────────
# CARREGAR ARQUIVOS
# ─────────────────────────────────────────

def listar_imagens(pasta):
    if not os.path.isdir(pasta):
        return []
    return sorted(
        glob.glob(os.path.join(pasta, "*.png")) +
        glob.glob(os.path.join(pasta, "*.jpg"))
    )

def carregar_banco(genero):
    """Carrega todos os caminhos de imagens por parte."""
    base = os.path.dirname(os.path.abspath(__file__))
    banco = {}
    # Rostos: usa faces/genero (rostos base extraídos sem cabelo/detalhes)
    banco["rosto"] = listar_imagens(os.path.join(base, "faces", genero))
    for parte in ["cabelo", "sobrancelha", "olhos", "nariz", "boca"]:
        banco[parte] = listar_imagens(
            os.path.join(base, "componentes", genero, parte)
        )
    return banco

# ─────────────────────────────────────────
# ITEM ARRASTÁVEL
# ─────────────────────────────────────────

HANDLE_R = 8

class ItemCanvas:
    def __init__(self, canvas, parte, img_pil, x, y, on_select_cb):
        self.canvas     = canvas
        self.parte      = parte
        self.orig       = img_pil.copy()
        self.x          = x
        self.y          = y
        self.w          = img_pil.width
        self.h          = img_pil.height
        self._on_select = on_select_cb
        self._photo     = None
        self.selecionado = False

        self._img_id = canvas.create_image(x, y, anchor="nw",
                                           image=self._foto())
        self._borda  = canvas.create_rectangle(
            x, y, x + self.w, y + self.h,
            outline="#60a5fa", width=2, dash=(5, 3), state="hidden"
        )
        self._handle = canvas.create_rectangle(
            x + self.w - HANDLE_R, y + self.h - HANDLE_R,
            x + self.w + HANDLE_R, y + self.h + HANDLE_R,
            fill="#60a5fa", outline="white", width=1, state="hidden"
        )

        canvas.tag_bind(self._img_id, "<ButtonPress-1>",   self._press)
        canvas.tag_bind(self._img_id, "<B1-Motion>",       self._drag)
        canvas.tag_bind(self._handle, "<ButtonPress-1>",   self._resize_press)
        canvas.tag_bind(self._handle, "<B1-Motion>",       self._resize_drag)

        self._dx = self._dy = 0
        self._rx = self._ry = self._rw = self._rh = 0

    def _foto(self):
        img = self.orig.resize((max(1, self.w), max(1, self.h)), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(img)
        return self._photo

    def _sync(self):
        self.canvas.coords(self._img_id, self.x, self.y)
        self.canvas.itemconfig(self._img_id, image=self._foto())
        self.canvas.coords(self._borda,
                           self.x - 1, self.y - 1,
                           self.x + self.w + 1, self.y + self.h + 1)
        hx = self.x + self.w
        hy = self.y + self.h
        self.canvas.coords(self._handle,
                           hx - HANDLE_R, hy - HANDLE_R,
                           hx + HANDLE_R, hy + HANDLE_R)
        self._raise()

    def _raise(self):
        self.canvas.tag_raise(self._img_id)
        self.canvas.tag_raise(self._borda)
        self.canvas.tag_raise(self._handle)

    def selecionar(self, v):
        self.selecionado = v
        s = "normal" if v else "hidden"
        self.canvas.itemconfig(self._borda,  state=s)
        self.canvas.itemconfig(self._handle, state=s)

    def _press(self, e):
        self._on_select(self)
        self.selecionar(True)
        self._dx = e.x - self.x
        self._dy = e.y - self.y

    def _drag(self, e):
        self.x = e.x - self._dx
        self.y = e.y - self._dy
        self._sync()

    def _resize_press(self, e):
        self._rx, self._ry = e.x, e.y
        self._rw, self._rh = self.w, self.h

    def _resize_drag(self, e):
        dx = e.x - self._rx
        dy = e.y - self._ry
        ratio = self._rw / self._rh if self._rh else 1
        if abs(dx) >= abs(dy):
            nw = max(20, self._rw + dx)
            nh = max(20, int(nw / ratio))
        else:
            nh = max(20, self._rh + dy)
            nw = max(20, int(nh * ratio))
        self.w, self.h = nw, nh
        self._sync()

    def destruir(self):
        self.canvas.delete(self._img_id)
        self.canvas.delete(self._borda)
        self.canvas.delete(self._handle)

    def exportar(self):
        return self.orig.resize((max(1, self.w), max(1, self.h)),
                                Image.LANCZOS), self.x, self.y

# ─────────────────────────────────────────
# CANVAS
# ─────────────────────────────────────────

class CanvasRetrato(tk.Canvas):
    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self.itens        = {}
        self._rosto_pil   = None
        self._rosto_id    = None
        self._rosto_photo = None
        self.bind("<ButtonPress-1>", self._clique_fundo)

    def _clique_fundo(self, e):
        ids      = self.find_overlapping(e.x, e.y, e.x, e.y)
        item_ids = set()
        for it in self.itens.values():
            item_ids.update([it._img_id, it._handle, it._borda])
        if not any(i in item_ids for i in ids):
            for it in self.itens.values():
                it.selecionar(False)

    def _on_select(self, selecionado):
        for it in self.itens.values():
            if it is not selecionado:
                it.selecionar(False)

    def definir_rosto(self, img_pil):
        self._rosto_pil   = img_pil
        photo             = ImageTk.PhotoImage(img_pil)
        if self._rosto_id:
            self.delete(self._rosto_id)
        self._rosto_photo = photo
        self._rosto_id    = self.create_image(0, 0, anchor="nw",
                                              image=self._rosto_photo)
        self._raise_itens()

    def _raise_itens(self):
        for it in self.itens.values():
            it._raise()

    def adicionar_item(self, parte, img_pil, x, y):
        if parte in self.itens:
            self.itens[parte].destruir()
        item = ItemCanvas(self, parte, img_pil, x, y, self._on_select)
        self.itens[parte] = item
        self._raise_itens()

    def remover_item(self, parte):
        if parte in self.itens:
            self.itens[parte].destruir()
            del self.itens[parte]

    def limpar(self):
        for it in list(self.itens.values()):
            it.destruir()
        self.itens.clear()
        if self._rosto_id:
            self.delete(self._rosto_id)
            self._rosto_id  = None
            self._rosto_pil = None
        self.delete("all")

    def exportar(self):
        comp = Image.new("RGBA", (CANVAS_W, CANVAS_H), (255, 255, 255, 255))
        if self._rosto_pil:
            rosto = self._rosto_pil.convert("RGBA")
            comp.paste(rosto, (0, 0), rosto)
        for parte in ["cabelo", "sobrancelha", "olhos", "nariz", "boca"]:
            if parte in self.itens:
                img, x, y = self.itens[parte].exportar()
                img = img.convert("RGBA")
                # Clip para não sair fora do canvas
                x, y = int(x), int(y)
                comp.paste(img, (x, y), img)
        return comp

# ─────────────────────────────────────────
# PAINEL DE SELEÇÃO (uma linha por parte)
# ─────────────────────────────────────────

class PainelParte(tk.Frame):
    """Uma linha com ← preview → contador para uma parte do rosto."""

    PREVIEW_W = 90
    PREVIEW_H = 70

    def __init__(self, parent, parte, imagens, on_change_cb, **kw):
        super().__init__(parent, bg="#1e293b", **kw)
        self.parte      = parte
        self.imagens    = imagens
        self.on_change  = on_change_cb
        self.idx        = -1   # -1 = nenhum selecionado
        self._photo     = None

        # Nome da parte
        tk.Label(
            self, text=NOMES_DISPLAY[parte],
            bg="#1e293b", fg="#94a3b8",
            font=("Segoe UI", 9, "bold"), width=12, anchor="w"
        ).grid(row=0, column=0, padx=(8, 4), pady=6)

        # Botão ←
        self._btn_prev = tk.Button(
            self, text="◀", command=self._anterior,
            bg="#334155", fg="white", font=("Segoe UI", 11, "bold"),
            relief="flat", width=2, cursor="hand2",
            activebackground="#475569", activeforeground="white"
        )
        self._btn_prev.grid(row=0, column=1, padx=2)

        # Preview
        self._preview_frame = tk.Frame(
            self, width=self.PREVIEW_W, height=self.PREVIEW_H,
            bg="#0f172a", highlightthickness=1,
            highlightbackground="#334155"
        )
        self._preview_frame.grid(row=0, column=2, padx=4)
        self._preview_frame.pack_propagate(False)

        self._preview_lbl = tk.Label(
            self._preview_frame,
            text="—", bg="#0f172a", fg="#475569",
            font=("Segoe UI", 9)
        )
        self._preview_lbl.place(relx=0.5, rely=0.5, anchor="center")

        # Botão →
        self._btn_next = tk.Button(
            self, text="▶", command=self._proximo,
            bg="#334155", fg="white", font=("Segoe UI", 11, "bold"),
            relief="flat", width=2, cursor="hand2",
            activebackground="#475569", activeforeground="white"
        )
        self._btn_next.grid(row=0, column=3, padx=2)

        # Contador
        self._contador = tk.Label(
            self, text=f"—/{len(imagens)}",
            bg="#1e293b", fg="#64748b",
            font=("Segoe UI", 8), width=7
        )
        self._contador.grid(row=0, column=4, padx=(4, 8))

        # Botão X (remover)
        tk.Button(
            self, text="✕", command=self._remover,
            bg="#1e293b", fg="#64748b", font=("Segoe UI", 9),
            relief="flat", cursor="hand2", width=2,
            activebackground="#1e293b", activeforeground="#ef4444"
        ).grid(row=0, column=5, padx=(0, 8))

        if not imagens:
            self._btn_prev.config(state="disabled")
            self._btn_next.config(state="disabled")
            self._contador.config(text="0/0")

    def _anterior(self):
        if not self.imagens:
            return
        self.idx = (self.idx - 1) % len(self.imagens)
        self._atualizar()

    def _proximo(self):
        if not self.imagens:
            return
        self.idx = (self.idx + 1) % len(self.imagens)
        self._atualizar()

    def _remover(self):
        self.idx = -1
        self._preview_lbl.config(image="", text="—")
        self._preview_lbl.image = None
        self._contador.config(text=f"—/{len(self.imagens)}")
        self.on_change(self.parte, None)

    def _atualizar(self):
        caminho = self.imagens[self.idx]
        try:
            img = Image.open(caminho).convert("RGBA")
            # Preview com fundo xadrez para mostrar transparência
            fundo = Image.new("RGBA", img.size, (30, 41, 59, 255))
            fundo.paste(img, mask=img)
            fundo.thumbnail((self.PREVIEW_W, self.PREVIEW_H), Image.LANCZOS)
            self._photo = ImageTk.PhotoImage(fundo)
            self._preview_lbl.config(image=self._photo, text="")
            self._preview_lbl.image = self._photo
        except Exception as e:
            self._preview_lbl.config(image="", text="Erro")

        self._contador.config(text=f"{self.idx + 1}/{len(self.imagens)}")
        self.on_change(self.parte, caminho)

    def caminho_atual(self):
        if self.idx < 0 or not self.imagens:
            return None
        return self.imagens[self.idx]

    def resetar(self):
        self.idx = -1
        self._preview_lbl.config(image="", text="—")
        self._preview_lbl.image = None
        self._contador.config(text=f"—/{len(self.imagens)}")

# ─────────────────────────────────────────
# INTERFACE PRINCIPAL
# ─────────────────────────────────────────

class RetratoFalado:
    def __init__(self, root):
        self.root    = root
        self.root.title("Retrato Falado")
        self.root.configure(bg="#0f172a")
        self.root.resizable(True, True)

        self.genero  = tk.StringVar(value="masculino")
        self.banco   = {}
        self.paineis = {}
        self._pontos = None
        self._composicao_atual = None

        self._build_ui()
        self._carregar_genero()

    # ─── UI ──────────────────────────────

    def _build_ui(self):
        # ── Título
        tk.Label(
            self.root, text="Retrato Falado",
            font=("Segoe UI", 16, "bold"),
            bg="#0f172a", fg="white"
        ).pack(pady=(14, 2))

        tk.Label(
            self.root,
            text="Sistema de Composição Facial • Computação Gráfica e Realidade Virtual",
            font=("Segoe UI", 8),
            bg="#0f172a", fg="#475569"
        ).pack(pady=(0, 10))

        # ── Gênero
        frame_genero = tk.Frame(self.root, bg="#0f172a")
        frame_genero.pack()
        tk.Label(frame_genero, text="Gênero:",
                 bg="#0f172a", fg="#94a3b8",
                 font=("Segoe UI", 9)).pack(side="left", padx=(0, 8))
        for texto, valor in [("Masculino", "masculino"), ("Feminino", "feminino")]:
            tk.Radiobutton(
                frame_genero, text=texto,
                variable=self.genero, value=valor,
                command=self._carregar_genero,
                bg="#0f172a", fg="white",
                selectcolor="#1e293b",
                activebackground="#0f172a",
                font=("Segoe UI", 10)
            ).pack(side="left", padx=10)

        # ── Corpo principal
        frame_corpo = tk.Frame(self.root, bg="#0f172a")
        frame_corpo.pack(fill="both", expand=True, padx=16, pady=10)

        # ── Painel esquerdo: controles
        frame_esq = tk.Frame(frame_corpo, bg="#0f172a")
        frame_esq.pack(side="left", fill="y", padx=(0, 16))

        tk.Label(
            frame_esq, text="COMPONENTES",
            bg="#0f172a", fg="#334155",
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=8, pady=(0, 4))

        # Separador
        tk.Frame(frame_esq, bg="#1e293b", height=1).pack(fill="x")

        # Painéis por parte
        self.frame_paineis = tk.Frame(frame_esq, bg="#0f172a")
        self.frame_paineis.pack(fill="x")

        # Separador
        tk.Frame(frame_esq, bg="#1e293b", height=1).pack(fill="x", pady=(4, 8))

        # Dica de uso
        tk.Label(
            frame_esq,
            text="◀ ▶  Navegue entre opções\n✕  Remove o componente\nArraste no canvas para ajustar\n↘ Handle azul para redimensionar",
            bg="#0f172a", fg="#334155",
            font=("Segoe UI", 8), justify="left"
        ).pack(anchor="w", padx=10, pady=(0, 10))

        # ── Painel direito: canvas
        frame_dir = tk.Frame(frame_corpo, bg="#0f172a")
        frame_dir.pack(side="left")

        self.canvas = CanvasRetrato(
            frame_dir,
            width=CANVAS_W, height=CANVAS_H,
            bg="#1e293b",
            highlightthickness=1,
            highlightbackground="#334155"
        )
        self.canvas.pack()

        tk.Label(
            frame_dir,
            text="Selecione um rosto base com ▶ em 'Rosto Base' para começar",
            bg="#0f172a", fg="#334155",
            font=("Segoe UI", 8)
        ).pack(pady=(4, 0))

        # ── Botões
        frame_btns = tk.Frame(self.root, bg="#0f172a")
        frame_btns.pack(pady=6)

        botoes = [
            ("🖼  Gerar Retrato",    self._gerar,   "#3b82f6"),
            ("💾 Salvar",            self._salvar,  "#10b981"),
            ("🔍 Buscar Suspeitos",  self._buscar,  "#8b5cf6"),
            ("🗑  Limpar Tudo",       self._limpar,  "#ef4444"),
        ]
        for texto, cmd, cor in botoes:
            tk.Button(
        frame_btns, text=texto, command=cmd,
        bg=cor, fg="white",
        font=("Segoe UI", 13, "bold"),
        relief="flat", padx=20, pady=12,
        cursor="hand2",
        activebackground=cor, activeforeground="white"
    ).pack(side="left", padx=8)

    # ─── Carregar gênero ─────────────────

    def _carregar_genero(self):
        # Limpa painéis antigos
        for w in self.frame_paineis.winfo_children():
            w.destroy()
        self.paineis.clear()
        self.canvas.limpar()
        self._pontos = None

        self.banco = carregar_banco(self.genero.get())

        # Linha separadora entre partes
        for parte in PARTES_ORDEM:
            painel = PainelParte(
                self.frame_paineis,
                parte,
                self.banco[parte],
                self._on_componente_change
            )
            painel.pack(fill="x", pady=1)
            self.paineis[parte] = painel

            # Linha divisória sutil
            tk.Frame(self.frame_paineis, bg="#1e293b", height=1).pack(fill="x")

    # ─── Callback ao mudar componente ────

    def _on_componente_change(self, parte, caminho):
        if caminho is None:
            self.canvas.remover_item(parte if parte != "rosto" else "rosto")
            return

        if parte == "rosto":
            self._carregar_rosto(caminho)
        else:
            self._colocar_componente(parte, caminho)

    def _carregar_rosto(self, caminho):
        try:
            rosto = Image.open(caminho).convert("RGBA")
            rosto = rosto.resize((CANVAS_W, CANVAS_H), Image.LANCZOS)

            # Tenta ler landmarks do JSON salvo pelo extrair_rostos_base.py
            import json
            json_path = os.path.splitext(caminho)[0] + "_landmarks.json"
            if os.path.exists(json_path):
                with open(json_path) as f:
                    lm = json.load(f)
                orig_w = lm.get("width",  CANVAS_W)
                orig_h = lm.get("height", CANVAS_H)
                sx = CANVAS_W / orig_w
                sy = CANVAS_H / orig_h
                self._pontos = {
                    k: (int(v[0] * sx), int(v[1] * sy))
                    for k, v in lm["pontos"].items()
                }
                print(f"[DEBUG] JSON lido: {json_path}")
                print(f"[DEBUG] Pontos escalados: {self._pontos}")
            else:
                # Fallback: detecta na imagem original da pasta rostos_100k
                nome_arquivo = os.path.basename(caminho)
                orig_path    = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "rostos_100k",
                    nome_arquivo.replace("rosto_", "rosto_").replace(".png", ".jpg")
                )
                if os.path.exists(orig_path):
                    orig = Image.open(orig_path).convert("RGBA")
                    orig = orig.resize((CANVAS_W, CANVAS_H), Image.LANCZOS)
                    self._pontos = detectar_landmarks(orig)
                else:
                    self._pontos = detectar_landmarks(rosto)

            self.canvas.definir_rosto(rosto)

            # Reposiciona componentes já colocados
            for parte in ["cabelo", "sobrancelha", "olhos", "nariz", "boca"]:
                cam = self.paineis[parte].caminho_atual()
                if cam:
                    self._colocar_componente(parte, cam)
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao carregar rosto:\n{e}")

    def _colocar_componente(self, parte, caminho):
        try:
            img = Image.open(caminho).convert("RGBA")

            # Recorta área visível (remove bordas totalmente transparentes)
            bbox = img.getbbox()
            if bbox:
                img = img.crop(bbox)

            # Calcula tamanho baseado na distância entre olhos
            dist = 140  # padrão se não houver landmarks
            if self._pontos:
                dist = abs(self._pontos["olho_dir"][0] -
                           self._pontos["olho_esq"][0])

            fator = FATORES_ESCALA.get(parte)
            if fator is None or parte == "cabelo":
                larg = CANVAS_W
                alt  = int(CANVAS_H * 0.45)
            else:
                larg = int(dist * fator)
                ratio = img.height / img.width if img.width > 0 else 1
                alt   = int(larg * ratio)

            larg = max(20, larg)
            alt  = max(20, alt)
            img  = img.resize((larg, alt), Image.LANCZOS)

            # Aplica color transfer se houver rosto base carregado
            if self.canvas._rosto_pil is not None:
                try:
                    img = color_transfer(img, self.canvas._rosto_pil)
                except Exception:
                    pass  # fallback silencioso: usa componente original

            x, y = self._posicao_inicial(parte, larg, alt, dist)
            self.canvas.adicionar_item(parte, img, x, y)

        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao carregar {parte}:\n{e}")

    def _posicao_inicial(self, parte, larg, alt, dist):
        """Calcula posição inicial baseada nos landmarks do JSON."""
        cx = CANVAS_W // 2
        cy = CANVAS_H // 2

        if self._pontos:
            oe   = self._pontos["olho_esq"]
            od   = self._pontos["olho_dir"]
            nr   = self._pontos["nariz"]
            boca = self._pontos["boca"]
            testa = self._pontos.get("testa", (cx, int(cy * 0.3)))

            cx = (oe[0] + od[0]) // 2   # centro horizontal entre olhos
            cy = (oe[1] + od[1]) // 2   # altura dos olhos

            # Distância vertical entre testa e olhos (referência de escala vertical)
            dist_v = cy - testa[1]  # ex: 285 - 161 = 124px

            # Sobrancelha: fica entre a testa e os olhos (mais baixo)
            sob_y = cy - int(dist_v * 0.42) - alt // 2

            # Olhos: sobe um pouco em relação ao landmark
            olho_y = cy - int(dist_v * 0.18) - alt // 2

            # Cabelo: posiciona acima da testa cobrindo o topo
            cab_y = max(0, testa[1] - int(dist_v * 0.8))

            return {
                "cabelo":      (CANVAS_W // 2 - larg // 2, cab_y),
                "sobrancelha": (cx - larg // 2, sob_y),
                "olhos":       (cx - larg // 2, olho_y),
                "nariz":       (nr[0] - larg // 2, nr[1] - alt // 2),
                "boca":        (boca[0] - larg // 2, boca[1] - alt // 2),
            }.get(parte, (cx - larg // 2, cy - alt // 2))

        # Sem landmarks: posiciona proporcionalmente no canvas
        return {
            "cabelo":      (cx - larg // 2, 0),
            "sobrancelha": (cx - larg // 2, int(CANVAS_H * 0.28) - alt),
            "olhos":       (cx - larg // 2, int(CANVAS_H * 0.35) - alt // 2),
            "nariz":       (cx - larg // 2, int(CANVAS_H * 0.50) - alt // 2),
            "boca":        (cx - larg // 2, int(CANVAS_H * 0.65) - alt // 2),
        }.get(parte, (cx - larg // 2, cy - alt // 2))

    # ─── Botões ───────────────────────────

    def _gerar(self):
        if self.canvas._rosto_pil is None:
            messagebox.showwarning("Atenção",
                                   "Selecione um rosto base primeiro (use ▶ em 'Rosto Base').")
            return

        comp = self.canvas.exportar()
        self._composicao_atual = comp

        # Janela de preview
        win = tk.Toplevel(self.root)
        win.title("Retrato Gerado")
        win.configure(bg="#0f172a")
        win.resizable(False, False)

        photo = ImageTk.PhotoImage(comp.resize((CANVAS_W, CANVAS_H), Image.LANCZOS))
        lbl   = tk.Label(win, image=photo, bg="#0f172a")
        lbl.image = photo
        lbl.pack(padx=16, pady=16)

        tk.Button(
            win, text="💾 Salvar esta imagem",
            command=self._salvar,
            bg="#10b981", fg="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat", padx=14, pady=7, cursor="hand2"
        ).pack(pady=(0, 14))

    def _salvar(self):
        if self._composicao_atual is None:
            if self.canvas._rosto_pil is None:
                messagebox.showwarning("Atenção", "Gere o retrato antes de salvar.")
                return
            self._composicao_atual = self.canvas.exportar()

        existentes = glob.glob(os.path.join(OUTPUT_DIR, "retrato_*.png"))
        numero     = len(existentes) + 1
        nome       = os.path.join(OUTPUT_DIR, f"retrato_{numero:03d}.png")
        self._composicao_atual.convert("RGB").save(nome)
        messagebox.showinfo("Salvo", f"Retrato salvo em:\n{nome}")

    def _buscar(self):
        if self.canvas._rosto_pil is None:
            messagebox.showwarning("Atenção", "Monte o retrato antes de buscar.")
            return
        try:
            from reconhecimento import buscar_similares, carregar_database
        except ImportError:
            messagebox.showerror(
                "Erro",
                "reconhecimento.py não encontrado.\n"
                "Coloque o arquivo na mesma pasta que main.py."
            )
            return
 
        retrato = self.canvas.exportar()
 
        if not hasattr(self, "_reconhecedor"):
            messagebox.showinfo(
                "Aguarde",
                "Carregando base de dados LFW...\nIsso pode levar alguns segundos."
            )
            # carregar_database() agora retorna 3 valores
            self._reconhecedor, self._nomes_db, self._fotos_db = carregar_database()
 
        top5 = buscar_similares(
            retrato,
            self._reconhecedor,
            self._nomes_db,
            self._fotos_db,
        )
        self._exibir_ranking(top5)
    def _exibir_ranking(self, top5):
        """
        top5: lista de dicts com chaves "nome", "similaridade", "foto"
        """
        win = tk.Toplevel(self.root)
        win.title("Suspeitos Encontrados")
        win.configure(bg="#0f172a")
        win.resizable(False, False)
 
        tk.Label(
            win,
            text="🔍  Top 5 Suspeitos Mais Parecidos",
            font=("Segoe UI", 13, "bold"),
            bg="#0f172a", fg="white",
        ).pack(pady=(16, 8))
 
        for i, resultado in enumerate(top5):
            nome = resultado["nome"]
            sim  = resultado["similaridade"]
            foto = resultado.get("foto")          # caminho direto da LFW
 
            frame = tk.Frame(win, bg="#1e293b")
            frame.pack(fill="x", padx=20, pady=4)
 
            # ── Foto da pessoa
            if foto and os.path.exists(foto):
                try:
                    img   = Image.open(foto).resize((56, 56), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    lbl   = tk.Label(frame, image=photo, bg="#1e293b")
                    lbl.image = photo          # evita garbage collection
                    lbl.pack(side="left", padx=10, pady=8)
                except Exception:
                    pass
            else:
                # placeholder cinza se não houver foto
                tk.Label(
                    frame, text="👤", font=("Segoe UI", 24),
                    bg="#1e293b", fg="#334155", width=3
                ).pack(side="left", padx=10, pady=8)
 
            # ── Nome (underscores → espaços)
            nome_display = nome.replace("_", " ")
            tk.Label(
                frame,
                text=f"#{i+1}  {nome_display}",
                font=("Segoe UI", 11, "bold"),
                bg="#1e293b", fg="white",
            ).pack(side="left", padx=8)
 
            # ── Porcentagem de similaridade
            cor = "#10b981" if sim >= 60 else "#f59e0b" if sim >= 30 else "#ef4444"
            tk.Label(
                frame,
                text=f"{sim:.1f}%",
                font=("Segoe UI", 12, "bold"),
                bg="#1e293b", fg=cor,
            ).pack(side="right", padx=16)
 
        tk.Button(
            win,
            text="Fechar",
            command=win.destroy,
            bg="#334155", fg="white",
            font=("Segoe UI", 10),
            relief="flat", padx=12, pady=5, cursor="hand2",
        ).pack(pady=(8, 16))

    def _limpar(self):
        self.canvas.limpar()
        self._pontos           = None
        self._composicao_atual = None
        for painel in self.paineis.values():
            painel.resetar()
# ─────────────────────────────────────────
# EXECUÇÃO
# ─────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1280x900")
    app = RetratoFalado(root)
    root.mainloop()
    face_mesh.close()