import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import torch
from PIL import Image, ImageDraw, ImageOps, ImageTk
from torchvision import transforms

from ViT import ViT

CHECKPOINT_PATH = Path(__file__).with_name("vit_mnist_checkpoint.pth")
CANVAS_SIZE = 320
PREVIEW_SIZE = 112
BRUSH_SIZE = 16

BG_COLOR = "#f5ecdd"
PANEL_COLOR = "#fff8ef"
PANEL_ALT = "#e9dccb"
INK = "#1f2430"
TEXT_MUTED = "#6f756e"
CANVAS_BG = "#0b1018"
DRAW_COLOR = "#fbfbfb"
GRID_COLOR = "#1c3347"
ACCENT = "#db6a3d"
ACCENT_SOFT = "#f2c9b7"
ACCENT_2 = "#0d8c8c"
BAR_BG = "#ddd4c8"
SUCCESS = "#3f9b7b"

if hasattr(Image, "Resampling"):
    RESAMPLE_NEAREST = Image.Resampling.NEAREST
else:
    RESAMPLE_NEAREST = Image.NEAREST


class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Transformer Sketch Console")
        self.root.configure(bg=BG_COLOR)
        self.root.geometry("980x640")
        self.root.minsize(920, 600)

        try:
            checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
        except FileNotFoundError:
            messagebox.showerror("Model Missing", f"Checkpoint not found:\n{CHECKPOINT_PATH}")
            root.destroy()
            return

        config = checkpoint["config"]
        self.num_patches = config.get("num_patches", 49)
        self.model = ViT(
            config["d_model"],
            config["num_heads"],
            config["dff"],
            config["dropout"],
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.model_summary = (
            f"d_model {config['d_model']}  |  heads {config['num_heads']}  |  "
            f"dff {config['dff']}  |  patches {self.num_patches}"
        )

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        self.result_var = tk.StringVar(value="--")
        self.detail_var = tk.StringVar(value="画一个清晰的数字，然后点击识别。")
        self.confidence_var = tk.StringVar(value="Confidence 0.00%")
        self.status_var = tk.StringVar(value="MODEL ONLINE")

        self.preview_photo = None
        self.predict_after_id = None
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self._build_ui()
        self.root.bind("<Escape>", self.clear_canvas)
        self.root.bind("<Control-l>", self.clear_canvas)
        self.clear_canvas()

    def _build_ui(self):
        shell = tk.Frame(self.root, bg=BG_COLOR)
        shell.pack(fill="both", expand=True, padx=20, pady=20)

        left_panel = tk.Frame(shell, bg=PANEL_COLOR, highlightbackground=INK, highlightthickness=1)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 14))

        right_panel = tk.Frame(shell, bg=PANEL_ALT, width=340, highlightbackground=INK, highlightthickness=1)
        right_panel.pack(side="right", fill="y")
        right_panel.pack_propagate(False)

        self._build_left_panel(left_panel)
        self._build_right_panel(right_panel)

    def _build_left_panel(self, parent):
        hero = tk.Frame(parent, bg=PANEL_COLOR)
        hero.pack(fill="x", padx=24, pady=(22, 10))

        tk.Label(
            hero,
            text="TRANSFORMER\nSKETCH CONSOLE",
            font=("Georgia", 24, "bold"),
            fg=INK,
            bg=PANEL_COLOR,
            justify="left",
        ).pack(anchor="w")

        tk.Label(
            hero,
            text="手写一个数字，让 ViT 在控制台里给出结果。",
            font=("Helvetica", 11),
            fg=TEXT_MUTED,
            bg=PANEL_COLOR,
        ).pack(anchor="w", pady=(8, 0))

        chip_row = tk.Frame(parent, bg=PANEL_COLOR)
        chip_row.pack(fill="x", padx=24, pady=(0, 10))

        self._make_chip(chip_row, "MODE", "ViT-4 Block", ACCENT).pack(side="left", padx=(0, 10))
        self._make_chip(chip_row, "INPUT", "49 x 16", ACCENT_2).pack(side="left", padx=(0, 10))
        self._make_chip(chip_row, "STATUS", self.status_var, SUCCESS, is_var=True).pack(side="left")

        board = tk.Frame(parent, bg=INK, highlightbackground=ACCENT, highlightthickness=2)
        board.pack(padx=24, pady=12)

        self.canvas = tk.Canvas(
            board,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg=CANVAS_BG,
            cursor="cross",
            bd=0,
            highlightthickness=0,
        )
        self.canvas.pack(padx=12, pady=12)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.schedule_auto_predict)

        action_row = tk.Frame(parent, bg=PANEL_COLOR)
        action_row.pack(fill="x", padx=24, pady=(4, 18))

        predict_button = tk.Button(
            action_row,
            text="识别数字",
            command=self.predict_digit,
            font=("Helvetica", 12, "bold"),
            bg=ACCENT,
            fg="#fff7f2",
            activebackground="#eb7f54",
            activeforeground="#fff7f2",
            bd=0,
            padx=20,
            pady=12,
            cursor="hand2",
        )
        predict_button.pack(side="left", padx=(0, 10))

        clear_button = tk.Button(
            action_row,
            text="重置画板",
            command=self.clear_canvas,
            font=("Helvetica", 12, "bold"),
            bg=INK,
            fg="#f7efe2",
            activebackground="#323949",
            activeforeground="#f7efe2",
            bd=0,
            padx=20,
            pady=12,
            cursor="hand2",
        )
        clear_button.pack(side="left")

        quick_clear = tk.Button(
            action_row,
            text="Esc 清空",
            command=self.clear_canvas,
            font=("Helvetica", 11, "bold"),
            bg=PANEL_ALT,
            fg=INK,
            activebackground="#dfd2c1",
            activeforeground=INK,
            bd=0,
            padx=16,
            pady=12,
            cursor="hand2",
        )
        quick_clear.pack(side="left", padx=(10, 0))

        footer = tk.Frame(parent, bg=PANEL_COLOR)
        footer.pack(fill="x", padx=24, pady=(0, 22))

        tk.Label(
            footer,
            text="Hint",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_2,
            bg=PANEL_COLOR,
        ).pack(anchor="w")

        tk.Label(
            footer,
            text="尽量写在中央区域，笔画粗一点，识别会更稳定。",
            font=("Helvetica", 10),
            fg=TEXT_MUTED,
            bg=PANEL_COLOR,
        ).pack(anchor="w", pady=(4, 0))

    def _build_right_panel(self, parent):
        header = tk.Frame(parent, bg=PANEL_ALT)
        header.pack(fill="x", padx=20, pady=(22, 12))

        tk.Label(
            header,
            text="Prediction Board",
            font=("Georgia", 20, "bold"),
            fg=INK,
            bg=PANEL_ALT,
        ).pack(anchor="w")

        tk.Label(
            header,
            text=self.model_summary,
            font=("Helvetica", 10),
            fg=TEXT_MUTED,
            bg=PANEL_ALT,
            justify="left",
            wraplength=280,
        ).pack(anchor="w", pady=(6, 0))

        result_card = tk.Frame(parent, bg=PANEL_COLOR, highlightbackground=INK, highlightthickness=1)
        result_card.pack(fill="x", padx=20, pady=(0, 14))

        result_header = tk.Frame(result_card, bg=PANEL_COLOR)
        result_header.pack(fill="x", padx=16, pady=(14, 6))

        tk.Label(
            result_header,
            text="MAIN READOUT",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_2,
            bg=PANEL_COLOR,
        ).pack(side="left")

        tk.Button(
            result_header,
            text="清空画板",
            command=self.clear_canvas,
            font=("Helvetica", 9, "bold"),
            bg=ACCENT_SOFT,
            fg=INK,
            activebackground="#f0bda7",
            activeforeground=INK,
            bd=0,
            padx=10,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        readout = tk.Frame(result_card, bg=PANEL_COLOR)
        readout.pack(fill="x", padx=16, pady=(0, 12))

        tk.Label(
            readout,
            textvariable=self.result_var,
            font=("Courier", 52, "bold"),
            fg=ACCENT,
            bg=PANEL_COLOR,
        ).pack(anchor="w")

        tk.Label(
            result_card,
            textvariable=self.detail_var,
            font=("Helvetica", 11),
            fg=TEXT_MUTED,
            bg=PANEL_COLOR,
            justify="left",
            wraplength=240,
        ).pack(anchor="w", padx=16, pady=(0, 14))

        preview_card = tk.Frame(parent, bg=PANEL_COLOR, highlightbackground=INK, highlightthickness=1)
        preview_card.pack(fill="x", padx=20, pady=(0, 14))

        tk.Label(
            preview_card,
            text="28 x 28 PREVIEW",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_2,
            bg=PANEL_COLOR,
        ).pack(anchor="w", padx=16, pady=(14, 8))

        preview_row = tk.Frame(preview_card, bg=PANEL_COLOR)
        preview_row.pack(fill="x", padx=16, pady=(0, 14))

        self.preview_label = tk.Label(
            preview_row,
            width=PREVIEW_SIZE,
            height=PREVIEW_SIZE,
            bg=CANVAS_BG,
            bd=0,
        )
        self.preview_label.pack(side="left")

        preview_text = tk.Frame(preview_row, bg=PANEL_COLOR)
        preview_text.pack(side="left", fill="both", expand=True, padx=(12, 0))

        tk.Label(
            preview_text,
            textvariable=self.confidence_var,
            font=("Helvetica", 11, "bold"),
            fg=INK,
            bg=PANEL_COLOR,
        ).pack(anchor="w", pady=(4, 10))

        self.confidence_canvas = tk.Canvas(
            preview_text,
            width=150,
            height=18,
            bg=BAR_BG,
            bd=0,
            highlightthickness=0,
        )
        self.confidence_canvas.pack(anchor="w")
        self.confidence_bar = self.confidence_canvas.create_rectangle(0, 0, 0, 18, fill=ACCENT, outline="")

        tk.Label(
            preview_text,
            text="这里显示送入模型前的标准化手写图。",
            font=("Helvetica", 10),
            fg=TEXT_MUTED,
            bg=PANEL_COLOR,
            justify="left",
            wraplength=150,
        ).pack(anchor="w", pady=(10, 0))

        top_card = tk.Frame(parent, bg=PANEL_COLOR, highlightbackground=INK, highlightthickness=1)
        top_card.pack(fill="x", padx=20, pady=(0, 14))

        tk.Label(
            top_card,
            text="TOP CANDIDATES",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_2,
            bg=PANEL_COLOR,
        ).pack(anchor="w", padx=16, pady=(14, 10))

        self.top_rows = []
        for _ in range(3):
            row = tk.Frame(top_card, bg=PANEL_COLOR)
            row.pack(fill="x", padx=16, pady=(0, 10))

            digit_var = tk.StringVar(value="-")
            prob_var = tk.StringVar(value="0.0%")

            tk.Label(
                row,
                textvariable=digit_var,
                width=3,
                font=("Courier", 18, "bold"),
                fg=INK,
                bg=PANEL_COLOR,
            ).pack(side="left")

            bar_canvas = tk.Canvas(
                row,
                width=150,
                height=16,
                bg=BAR_BG,
                bd=0,
                highlightthickness=0,
            )
            bar_canvas.pack(side="left", padx=8)
            bar_id = bar_canvas.create_rectangle(0, 0, 0, 16, fill=ACCENT_2, outline="")

            tk.Label(
                row,
                textvariable=prob_var,
                width=7,
                anchor="e",
                font=("Helvetica", 10, "bold"),
                fg=TEXT_MUTED,
                bg=PANEL_COLOR,
            ).pack(side="right")

            self.top_rows.append((digit_var, prob_var, bar_canvas, bar_id))

        notes = tk.Frame(parent, bg=PANEL_ALT)
        notes.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        tk.Label(
            notes,
            text="Session Notes",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_2,
            bg=PANEL_ALT,
        ).pack(anchor="w")

        tk.Label(
            notes,
            text=(
                "这版界面会同时展示主预测、预处理预览和 Top-3 分布。\n"
                "如果结果飘得厉害，通常是训练轮数还不够，或者数字没有写在中央。"
            ),
            font=("Helvetica", 10),
            fg=TEXT_MUTED,
            bg=PANEL_ALT,
            justify="left",
            wraplength=250,
        ).pack(anchor="w", pady=(6, 0))

    def _make_chip(self, parent, title, content, color, is_var=False):
        frame = tk.Frame(parent, bg=PANEL_ALT, highlightbackground=color, highlightthickness=1)

        tk.Label(
            frame,
            text=title,
            font=("Helvetica", 8, "bold"),
            fg=color,
            bg=PANEL_ALT,
        ).pack(anchor="w", padx=10, pady=(6, 0))

        label_kwargs = {
            "font": ("Helvetica", 10, "bold"),
            "fg": INK,
            "bg": PANEL_ALT,
        }
        if is_var:
            tk.Label(frame, textvariable=content, **label_kwargs).pack(anchor="w", padx=10, pady=(2, 8))
        else:
            tk.Label(frame, text=content, **label_kwargs).pack(anchor="w", padx=10, pady=(2, 8))

        return frame

    def _draw_canvas_grid(self):
        self.canvas.delete("grid")
        step = CANVAS_SIZE // 8
        for offset in range(step, CANVAS_SIZE, step):
            self.canvas.create_line(offset, 0, offset, CANVAS_SIZE, fill=GRID_COLOR, width=1, tags="grid")
            self.canvas.create_line(0, offset, CANVAS_SIZE, offset, fill=GRID_COLOR, width=1, tags="grid")
        self.canvas.create_rectangle(1, 1, CANVAS_SIZE - 1, CANVAS_SIZE - 1, outline="#29445f", width=2, tags="grid")

    def _set_preview_image(self, image):
        preview = image.resize((PREVIEW_SIZE, PREVIEW_SIZE), RESAMPLE_NEAREST)
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self.preview_photo)

    def _update_top_candidates(self, top_values, top_indices):
        for row, value, idx in zip(self.top_rows, top_values, top_indices):
            digit_var, prob_var, bar_canvas, bar_id = row
            score = value.item()
            digit_var.set(str(idx.item()))
            prob_var.set(f"{score:.1%}")
            bar_canvas.coords(bar_id, 0, 0, 150 * score, 16)

    def paint(self, event):
        x1 = event.x - BRUSH_SIZE
        y1 = event.y - BRUSH_SIZE
        x2 = event.x + BRUSH_SIZE
        y2 = event.y + BRUSH_SIZE
        self.canvas.create_oval(x1, y1, x2, y2, fill=DRAW_COLOR, outline=DRAW_COLOR)
        self.draw.ellipse((x1, y1, x2, y2), fill=255)

    def schedule_auto_predict(self, _event=None):
        if self.predict_after_id is not None:
            self.root.after_cancel(self.predict_after_id)
        self.predict_after_id = self.root.after(120, self.predict_digit)

    def clear_canvas(self, _event=None):
        if self.predict_after_id is not None:
            self.root.after_cancel(self.predict_after_id)
            self.predict_after_id = None
        self.canvas.delete("all")
        self._draw_canvas_grid()
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.result_var.set("--")
        self.detail_var.set("画一个清晰的数字，然后点击识别。")
        self.confidence_var.set("Confidence 0.00%")
        self.status_var.set("MODEL ONLINE")
        self.confidence_canvas.coords(self.confidence_bar, 0, 0, 0, 18)

        empty_preview = Image.new("L", (28, 28), color=0)
        self._set_preview_image(empty_preview)

        for digit_var, prob_var, bar_canvas, bar_id in self.top_rows:
            digit_var.set("-")
            prob_var.set("0.0%")
            bar_canvas.coords(bar_id, 0, 0, 0, 16)

    def preprocess_image(self):
        bbox = self.image.getbbox()
        if bbox is None:
            return None, None

        digit = self.image.crop(bbox)
        digit = ImageOps.pad(digit, (20, 20), color=0, centering=(0.5, 0.5))
        background = Image.new("L", (28, 28), color=0)
        background.paste(digit, (4, 4))

        tensor = self.transform(background).unsqueeze(0)
        patches_per_side = int(self.num_patches ** 0.5)
        patch_h = tensor.size(2) // patches_per_side
        patch_w = tensor.size(3) // patches_per_side
        tensor = tensor.reshape(
            tensor.size(0),
            patches_per_side,
            patch_h,
            patches_per_side,
            patch_w,
        )
        tensor = tensor.permute(0, 1, 3, 2, 4)
        tensor = tensor.reshape(tensor.size(0), self.num_patches, patch_h * patch_w)
        return tensor, background

    def predict_digit(self):
        self.predict_after_id = None
        try:
            tensor, preview = self.preprocess_image()
            if tensor is None:
                self.result_var.set("--")
                self.detail_var.set("画板还是空的，先写一个数字再试试。")
                self.confidence_var.set("Confidence 0.00%")
                self.status_var.set("NO INPUT")
                self.confidence_canvas.coords(self.confidence_bar, 0, 0, 0, 18)
                return

            with torch.inference_mode():
                output = self.model(tensor)
                probabilities = torch.softmax(output, dim=1)
                predicted = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted].item()
                top_values, top_indices = torch.topk(probabilities[0], 3)

            self.status_var.set("PREDICTION READY")
            self.result_var.set(str(predicted))
            self.detail_var.set("Transformer 已完成识别。数字越居中、越清晰，结果通常越稳定。")
            self.confidence_var.set(f"Confidence {confidence:.2%}")
            self.confidence_canvas.coords(self.confidence_bar, 0, 0, 150 * confidence, 18)
            self._set_preview_image(preview)
            self._update_top_candidates(top_values, top_indices)
        except Exception as exc:
            self.status_var.set("ERROR")
            messagebox.showerror("Prediction Error", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    if root.winfo_exists():
        root.mainloop()
