
import os
import threading
import random
from pathlib import Path

import customtkinter as ctk
from tkinter import filedialog, messagebox
import torch
from diffusers import StableDiffusionXLPipeline

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Local Image Generator")
        self.geometry("900x700")

        self.model_var = ctk.StringVar()
        self.output_var = ctk.StringVar(value=str(Path("outputs").resolve()))
        Path(self.output_var.get()).mkdir(exist_ok=True)

        ctk.CTkLabel(self, text="Model").pack(anchor="w", padx=10, pady=(10, 0))
        self.model_box = ctk.CTkComboBox(self, variable=self.model_var, values=self.find_models())
        self.model_box.pack(fill="x", padx=10)

        ctk.CTkButton(self, text="Refresh Models", command=self.refresh_models).pack(padx=10, pady=5)

        ctk.CTkLabel(self, text="Prompt").pack(anchor="w", padx=10)
        self.prompt = ctk.CTkTextbox(self, height=120)
        self.prompt.pack(fill="x", padx=10)

        ctk.CTkLabel(self, text="Negative Prompt").pack(anchor="w", padx=10)
        self.neg = ctk.CTkTextbox(self, height=80)
        self.neg.pack(fill="x", padx=10)

        row = ctk.CTkFrame(self)
        row.pack(fill="x", padx=10, pady=10)

        self.width = ctk.CTkEntry(row)
        self.width.insert(0, "1024")
        self.width.pack(side="left", padx=5)

        self.height = ctk.CTkEntry(row)
        self.height.insert(0, "1024")
        self.height.pack(side="left", padx=5)

        self.steps = ctk.CTkEntry(row)
        self.steps.insert(0, "30")
        self.steps.pack(side="left", padx=5)

        self.cfg = ctk.CTkEntry(row)
        self.cfg.insert(0, "7.5")
        self.cfg.pack(side="left", padx=5)

        self.seed = ctk.CTkEntry(row)
        self.seed.insert(0, "random")
        self.seed.pack(side="left", padx=5)

        out = ctk.CTkFrame(self)
        out.pack(fill="x", padx=10)

        self.out_entry = ctk.CTkEntry(out, textvariable=self.output_var)
        self.out_entry.pack(side="left", fill="x", expand=True)

        ctk.CTkButton(out, text="Browse", command=self.pick_output).pack(side="left", padx=5)

        self.status = ctk.CTkLabel(self, text="Ready")
        self.status.pack(pady=10)

        self.gen_btn = ctk.CTkButton(self, text="Generate", command=self.start_generation)
        self.gen_btn.pack(pady=20)

    def find_models(self):
        return sorted([p.name for p in MODELS_DIR.glob("*.safetensors")]) or ["<no models found>"]

    def refresh_models(self):
        vals = self.find_models()
        self.model_box.configure(values=vals)
        self.model_var.set(vals[0])

    def pick_output(self):
        d = filedialog.askdirectory()
        if d:
            self.output_var.set(d)

    def start_generation(self):
        threading.Thread(target=self.generate, daemon=True).start()

    def generate(self):
        if self.model_var.get().startswith("<"):
            messagebox.showerror("Error", "No models found.")
            return

        self.gen_btn.configure(state="disabled")
        self.status.configure(text="Loading model...")

        model = MODELS_DIR / self.model_var.get()

        pipe = StableDiffusionXLPipeline.from_single_file(
            str(model),
            torch_dtype=torch.float16,
            use_safetensors=True,
        ).to("cuda")

        seed_text = self.seed.get().strip()
        if seed_text.lower() == "random":
            seed = random.randint(0, 2**32 - 1)
        else:
            seed = int(seed_text)

        generator = torch.Generator("cuda").manual_seed(seed)

        self.status.configure(text="Generating...")

        image = pipe(
            prompt=self.prompt.get("1.0", "end").strip(),
            negative_prompt=self.neg.get("1.0", "end").strip(),
            width=int(self.width.get()),
            height=int(self.height.get()),
            num_inference_steps=int(self.steps.get()),
            guidance_scale=float(self.cfg.get()),
            generator=generator,
        ).images[0]

        outfile = Path(self.output_var.get()) / f"image_{seed}.png"
        image.save(outfile)

        self.status.configure(text=f"Saved: {outfile}")
        self.gen_btn.configure(state="normal")


if __name__ == "__main__":
    app = App()
    app.refresh_models()
    app.mainloop()
