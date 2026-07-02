import gc
import json
import os
import random
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox

# Project paths
APP_DIR = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "src" else Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
OUTPUTS_DIR = APP_DIR / "outputs"
SETTINGS_FILE = APP_DIR / "settings.json"

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# Keep Hugging Face cache/state inside this repo, not in C:\Users\<you>\.cache.
# If you want to wipe all model/cache data, delete the models folder.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / ".hf_home"))
os.environ.setdefault("HF_HUB_CACHE", str(MODELS_DIR / ".hf_hub_cache"))

import customtkinter as ctk
import torch
from diffusers import DiffusionPipeline, FluxPipeline, StableDiffusionXLPipeline
from huggingface_hub import snapshot_download


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


@dataclass
class ModelInfo:
    display_name: str
    path: Path
    kind: str
    source: str
    model_id: str | None = None


def repo_id_to_folder_name(repo_id: str) -> str:
    """
    black-forest-labs/FLUX.1-schnell -> black-forest-labs--FLUX.1-schnell
    """
    repo_id = repo_id.strip().strip("/")
    return repo_id.replace("/", "--")


def folder_name_to_repo_id(folder_name: str) -> str:
    """
    black-forest-labs--FLUX.1-schnell -> black-forest-labs/FLUX.1-schnell
    """
    return folder_name.replace("--", "/")


def clean_filename(name: str) -> str:
    name = name.strip() or "image"
    name = re.sub(r'[<>:"/\\|?*]+', "_", name)
    name = re.sub(r"\s+", "_", name)
    return name[:120] or "image"


class LocalImageGenerator(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Crow Gen")
        self.geometry("1040x840")
        self.minsize(960, 760)

        self.pipe = None
        self.loaded_model_key = None
        self.models: list[ModelInfo] = []
        self.settings = self.load_settings()

        self.model_var = ctk.StringVar()
        self.hf_model_var = ctk.StringVar(value=self.settings.get("hf_model_id", "black-forest-labs/FLUX.1-schnell"))
        self.output_var = ctk.StringVar(value=self.settings.get("output_dir", str(OUTPUTS_DIR)))
        self.filename_var = ctk.StringVar(value=self.settings.get("filename", "image"))
        self.width_var = ctk.StringVar(value=str(self.settings.get("width", 1024)))
        self.height_var = ctk.StringVar(value=str(self.settings.get("height", 1024)))
        self.steps_var = ctk.StringVar(value=str(self.settings.get("steps", 4)))
        self.cfg_var = ctk.StringVar(value=str(self.settings.get("cfg", 0.0)))
        self.seed_var = ctk.StringVar(value=str(self.settings.get("seed", "random")))

        self.build_ui()
        self.refresh_models()

    def build_ui(self):
        root = ctk.CTkFrame(self)
        root.pack(fill="both", expand=True, padx=14, pady=14)

        title = ctk.CTkLabel(root, text="Crow Gen", font=ctk.CTkFont(size=28, weight="bold"))
        title.pack(anchor="w", padx=14, pady=(12, 4))

        subtitle = ctk.CTkLabel(
            root,
            text="Local Hugging Face / Diffusers image generator. Models stay inside this repo's models folder.",
        )
        subtitle.pack(anchor="w", padx=14, pady=(0, 12))

        # Installed model selector
        model_row = ctk.CTkFrame(root)
        model_row.pack(fill="x", padx=14, pady=6)

        ctk.CTkLabel(model_row, text="Installed Model").pack(side="left", padx=(8, 8))
        self.model_box = ctk.CTkComboBox(model_row, variable=self.model_var, values=[], width=570)
        self.model_box.pack(side="left", fill="x", expand=True, padx=8)

        ctk.CTkButton(model_row, text="Refresh", width=100, command=self.refresh_models).pack(side="left", padx=8)
        ctk.CTkButton(model_row, text="Unload", width=100, command=self.unload_model).pack(side="left", padx=8)

        # HF downloader
        download_frame = ctk.CTkFrame(root)
        download_frame.pack(fill="x", padx=14, pady=6)

        ctk.CTkLabel(download_frame, text="Hugging Face ID").pack(side="left", padx=(8, 8))
        self.hf_entry = ctk.CTkEntry(download_frame, textvariable=self.hf_model_var)
        self.hf_entry.pack(side="left", fill="x", expand=True, padx=8)

        self.download_button = ctk.CTkButton(download_frame, text="Download to models/", width=170, command=self.start_download)
        self.download_button.pack(side="left", padx=8)

        hint = ctk.CTkLabel(
            root,
            text='Example: black-forest-labs/FLUX.1-schnell. Downloaded folders use "--" instead of "/" so they are easy to wipe.',
            font=ctk.CTkFont(size=12),
        )
        hint.pack(anchor="w", padx=22, pady=(0, 8))

        # Prompt boxes
        prompt_frame = ctk.CTkFrame(root)
        prompt_frame.pack(fill="both", expand=True, padx=14, pady=8)

        ctk.CTkLabel(prompt_frame, text="Prompt").pack(anchor="w", padx=10, pady=(10, 0))
        self.prompt_box = ctk.CTkTextbox(prompt_frame, height=150)
        self.prompt_box.pack(fill="both", expand=True, padx=10, pady=8)
        self.prompt_box.insert(
            "1.0",
            self.settings.get(
                "prompt",
                "a cinematic fantasy book cover, mysterious magical shop at night, highly detailed",
            ),
        )

        ctk.CTkLabel(prompt_frame, text="Negative Prompt").pack(anchor="w", padx=10, pady=(4, 0))
        self.negative_box = ctk.CTkTextbox(prompt_frame, height=80)
        self.negative_box.pack(fill="x", padx=10, pady=(8, 12))
        self.negative_box.insert("1.0", self.settings.get("negative_prompt", "blurry, low quality, watermark, text"))

        # Options
        options = ctk.CTkFrame(root)
        options.pack(fill="x", padx=14, pady=8)

        self.add_labeled_entry(options, "Width", self.width_var, 90)
        self.add_labeled_entry(options, "Height", self.height_var, 90)
        self.add_labeled_entry(options, "Steps", self.steps_var, 90)
        self.add_labeled_entry(options, "CFG", self.cfg_var, 90)
        self.add_labeled_entry(options, "Seed", self.seed_var, 150)

        # Output folder
        out_row = ctk.CTkFrame(root)
        out_row.pack(fill="x", padx=14, pady=8)

        ctk.CTkLabel(out_row, text="Output").pack(side="left", padx=(8, 8))
        ctk.CTkEntry(out_row, textvariable=self.output_var).pack(side="left", fill="x", expand=True, padx=8)
        ctk.CTkButton(out_row, text="Browse", width=100, command=self.pick_output).pack(side="left", padx=8)

        # Filename
        name_row = ctk.CTkFrame(root)
        name_row.pack(fill="x", padx=14, pady=8)

        ctk.CTkLabel(name_row, text="Filename").pack(side="left", padx=(8, 8))
        ctk.CTkEntry(name_row, textvariable=self.filename_var).pack(side="left", fill="x", expand=True, padx=8)

        # Generate
        action_row = ctk.CTkFrame(root)
        action_row.pack(fill="x", padx=14, pady=(12, 8))

        self.generate_button = ctk.CTkButton(action_row, text="Generate", height=44, command=self.start_generation)
        self.generate_button.pack(side="left", fill="x", expand=True, padx=8, pady=8)

        self.status_label = ctk.CTkLabel(root, text="Ready")
        self.status_label.pack(anchor="w", padx=20, pady=(4, 12))

    def add_labeled_entry(self, parent, label, var, width):
        box = ctk.CTkFrame(parent)
        box.pack(side="left", padx=8, pady=8)
        ctk.CTkLabel(box, text=label).pack(anchor="w", padx=8, pady=(6, 0))
        ctk.CTkEntry(box, textvariable=var, width=width).pack(padx=8, pady=(2, 8))

    def set_status(self, text: str):
        self.after(0, lambda: self.status_label.configure(text=text))

    def set_busy(self, busy: bool):
        state = "disabled" if busy else "normal"
        self.after(0, lambda: self.generate_button.configure(state=state))
        self.after(0, lambda: self.download_button.configure(state=state))

    def load_settings(self):
        if SETTINGS_FILE.exists():
            try:
                return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save_settings(self):
        try:
            data = {
                "hf_model_id": self.hf_model_var.get().strip(),
                "selected_model": self.model_var.get(),
                "output_dir": self.output_var.get(),
                "filename": self.filename_var.get(),
                "width": int(self.width_var.get()),
                "height": int(self.height_var.get()),
                "steps": int(self.steps_var.get()),
                "cfg": float(self.cfg_var.get()),
                "seed": self.seed_var.get(),
                "prompt": self.prompt_box.get("1.0", "end").strip(),
                "negative_prompt": self.negative_box.get("1.0", "end").strip(),
            }
            SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            # Settings should never break generation.
            pass

    def detect_model_kind(self, folder: Path) -> str:
        model_index = folder / "model_index.json"
        if not model_index.exists():
            return "unknown"

        try:
            data = json.loads(model_index.read_text(encoding="utf-8"))
            class_name = str(data.get("_class_name", "")).lower()
            if "flux" in class_name or "flux" in folder.name.lower():
                return "flux"
            if "stable" in class_name or "sdxl" in class_name:
                return "diffusers"
            return "diffusers"
        except Exception:
            if "flux" in folder.name.lower():
                return "flux"
            return "diffusers"

    def read_model_id(self, folder: Path) -> str | None:
        marker = folder / "model_id.txt"
        if marker.exists():
            model_id = marker.read_text(encoding="utf-8").strip()
            return model_id or None

        # For app-downloaded folders:
        # black-forest-labs--FLUX.1-schnell -> black-forest-labs/FLUX.1-schnell
        if "--" in folder.name:
            return folder_name_to_repo_id(folder.name)

        return None

    def scan_models(self):
        found: list[ModelInfo] = []

        # Single-file SDXL checkpoints manually dropped into models/
        for p in sorted(MODELS_DIR.glob("*.safetensors")):
            found.append(
                ModelInfo(
                    display_name=f"{p.name}  [SDXL checkpoint]",
                    path=p,
                    kind="sdxl_single",
                    source="single_file",
                    model_id=None,
                )
            )

        # Diffusers folders inside models/
        for p in sorted(MODELS_DIR.iterdir()):
            if not p.is_dir():
                continue

            # Ignore our repo-local Hugging Face cache folders.
            if p.name.startswith(".hf_") or p.name.startswith(".cache"):
                continue

            model_index = p / "model_index.json"
            if not model_index.exists():
                continue

            kind = self.detect_model_kind(p)
            model_id = self.read_model_id(p)
            label = "FLUX" if kind == "flux" else "Diffusers"
            name = model_id or p.name
            found.append(
                ModelInfo(
                    display_name=f"{name}  [{label} folder]",
                    path=p,
                    kind=kind,
                    source="folder",
                    model_id=model_id,
                )
            )

        return found

    def refresh_models(self):
        self.models = self.scan_models()
        names = [m.display_name for m in self.models] or ["<no models found>"]
        self.model_box.configure(values=names)

        previous = self.settings.get("selected_model")
        if previous in names:
            self.model_var.set(previous)
        else:
            self.model_var.set(names[0])

        self.set_status(f"Found {len(self.models)} model(s) in {MODELS_DIR}")

    def pick_output(self):
        folder = filedialog.askdirectory()
        if folder:
            self.output_var.set(folder)
            self.save_settings()

    def unload_model(self):
        self.pipe = None
        self.loaded_model_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.set_status("Model unloaded")

    def get_selected_model(self):
        selected = self.model_var.get()
        for model in self.models:
            if model.display_name == selected:
                return model
        return None

    def start_download(self):
        threading.Thread(target=self.download_model, daemon=True).start()

    def download_model(self):
        repo_id = self.hf_model_var.get().strip()

        if not repo_id or "/" not in repo_id:
            self.after(0, lambda: messagebox.showerror("Invalid model ID", "Use a Hugging Face ID like black-forest-labs/FLUX.1-schnell"))
            return

        target_dir = MODELS_DIR / repo_id_to_folder_name(repo_id)

        try:
            self.set_busy(True)
            self.set_status(f"Downloading {repo_id} into {target_dir}...")

            target_dir.mkdir(parents=True, exist_ok=True)

            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target_dir),
                cache_dir=str(MODELS_DIR / ".hf_hub_cache"),
                local_files_only=False,
            )

            (target_dir / "model_id.txt").write_text(repo_id, encoding="utf-8")

            if not (target_dir / "model_index.json").exists():
                raise RuntimeError(
                    "Download finished, but model_index.json was not found. "
                    "This may not be a full Diffusers text-to-image model."
                )

            self.save_settings()
            self.after(0, self.refresh_models)
            self.set_status(f"Downloaded: {repo_id}")

        except Exception as e:
            err = str(e)
            self.set_status("Download failed")
            self.after(0, lambda err=err: messagebox.showerror("Download failed", err))
        finally:
            self.set_busy(False)

    def start_generation(self):
        self.set_busy(True)
        threading.Thread(target=self.generate_image, daemon=True).start()

    def load_pipeline(self, model: ModelInfo):
        key = str(model.path.resolve())

        if self.pipe is not None and self.loaded_model_key == key:
            return self.pipe

        self.unload_model()
        self.set_status(f"Loading model: {model.display_name}")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not found. This app is currently set up for NVIDIA CUDA.")

        if model.kind == "flux":
            pipe = FluxPipeline.from_pretrained(
                str(model.path),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            # Better for laptop GPUs. Requires accelerate.
            pipe.enable_model_cpu_offload()

        elif model.kind == "sdxl_single":
            pipe = StableDiffusionXLPipeline.from_single_file(
                str(model.path),
                torch_dtype=torch.float16,
                use_safetensors=True,
            ).to("cuda")

        else:
            # Do not force safetensors here. Some small/test Diffusers models
            # only ship .bin weights, and forcing safetensors makes them fail.
            pipe = DiffusionPipeline.from_pretrained(
                str(model.path),
                torch_dtype=torch.float16,
                local_files_only=True,
            ).to("cuda")

        self.pipe = pipe
        self.loaded_model_key = key
        return pipe

    def validate_generation_settings(self):
        width = int(self.width_var.get())
        height = int(self.height_var.get())
        steps = int(self.steps_var.get())
        cfg = float(self.cfg_var.get())

        if width <= 0 or height <= 0:
            raise ValueError("Width and height must be positive.")
        if width % 8 != 0 or height % 8 != 0:
            raise ValueError("Width and height should be divisible by 8.")
        if steps <= 0:
            raise ValueError("Steps must be positive.")

        return width, height, steps, cfg

    def generate_image(self):
        try:
            model = self.get_selected_model()
            if model is None:
                raise RuntimeError("No model selected. Download a model or put one inside the models folder, then click Refresh.")

            prompt = self.prompt_box.get("1.0", "end").strip()
            negative_prompt = self.negative_box.get("1.0", "end").strip()

            if not prompt:
                raise RuntimeError("Prompt is empty.")

            width, height, steps, cfg = self.validate_generation_settings()

            seed_text = self.seed_var.get().strip()
            seed = random.randint(0, 2**32 - 1) if seed_text.lower() in ("", "random", "rand") else int(seed_text)

            output_dir = Path(self.output_var.get())
            output_dir.mkdir(parents=True, exist_ok=True)

            base_name = clean_filename(self.filename_var.get())
            outfile = output_dir / f"{base_name}_{seed}.png"

            self.save_settings()
            pipe = self.load_pipeline(model)

            self.set_status(f"Generating image with seed {seed}...")

            if model.kind == "flux":
                generator = torch.Generator("cpu").manual_seed(seed)
                image = pipe(
                    prompt=prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    generator=generator,
                ).images[0]
            else:
                generator = torch.Generator("cuda").manual_seed(seed)
                image = pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    generator=generator,
                ).images[0]

            image.save(outfile)
            self.set_status(f"Saved: {outfile}")

        except Exception as e:
            err = str(e)
            self.set_status("Generation failed")
            self.after(0, lambda err=err: messagebox.showerror("Generation failed", err))
        finally:
            self.set_busy(False)


if __name__ == "__main__":
    app = LocalImageGenerator()
    app.mainloop()
