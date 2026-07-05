import gc
import json
import os
import random
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox

APP_DIR = (
    Path(__file__).resolve().parent.parent
    if Path(__file__).resolve().parent.name == "src"
    else Path(__file__).resolve().parent
)
MODELS_DIR = APP_DIR / "models"
OUTPUTS_DIR = APP_DIR / "outputs"
SETTINGS_FILE = APP_DIR / ".settings/settings.json"
HF_HOME_DIR = MODELS_DIR / ".hf_home"
HF_CACHE_DIR = MODELS_DIR / ".hf_hub_cache"

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
HF_HOME_DIR.mkdir(exist_ok=True)
HF_CACHE_DIR.mkdir(exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_HOME_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR))

import customtkinter as ctk
import torch
from diffusers import (DiffusionPipeline, FluxPipeline,
                       StableDiffusionXLPipeline)
from huggingface_hub import HfApi, hf_hub_download

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

DOWNLOAD_MARKER = ".download_incomplete"
MODEL_ID_FILE = "model_id.txt"
PROMPT_HISTORY_LIMIT = 20


@dataclass
class ModelInfo:
    display_name: str
    path: Path
    kind: str
    source: str
    model_id: str | None
    compatible: bool
    reason: str
    incomplete: bool
    size_bytes: int = 0


def repo_id_to_folder_name(repo_id: str) -> str:
    return repo_id.strip().strip("/").replace("/", "--")


def folder_name_to_repo_id(folder_name: str) -> str:
    return folder_name.replace("--", "/")


def clean_filename(name: str) -> str:
    name = name.strip() or "image"
    name = re.sub(r'[<>:"/\\|?*]+', "_", name)
    name = re.sub(r"\s+", "_", name)
    return name[:120] or "image"


def parse_torch_version(version_text: str) -> tuple[int, int, int]:
    base = version_text.split("+")[0]
    parts = base.split(".")
    nums = []
    for part in parts[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])


def format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    units = ["B", "KB", "MB", "GB", "TB"]
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


class LocalImageGenerator(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Crow Gen")
        self.geometry("1180x760")
        self.minsize(1040, 700)

        self.pipe = None
        self.loaded_model_key = None
        self.models: list[ModelInfo] = []
        self.settings = self.load_settings()

        self.is_loading = False
        self.is_generating = False
        self.is_downloading = False
        self.is_checking = False
        self.is_verifying = False
        self.download_cancel_requested = False

        self.model_var = ctk.StringVar()
        self.hf_model_var = ctk.StringVar(
            value=self.settings.get(
                "hf_model_id", "stabilityai/stable-diffusion-xl-base-1.0"
            )
        )
        self.output_var = ctk.StringVar(
            value=self.settings.get("output_dir", str(OUTPUTS_DIR))
        )
        self.filename_var = ctk.StringVar(value=self.settings.get("filename", "image"))
        self.width_var = ctk.StringVar(value=str(self.settings.get("width", 1024)))
        self.height_var = ctk.StringVar(value=str(self.settings.get("height", 1024)))
        self.steps_var = ctk.StringVar(value=str(self.settings.get("steps", 12)))
        self.cfg_var = ctk.StringVar(value=str(self.settings.get("cfg", 7.0)))
        self.seed_var = ctk.StringVar(value=str(self.settings.get("seed", "random")))
        self.prompt_history = self.settings.get("prompt_history", [])

        self.build_ui()
        self.refresh_models()

    def build_ui(self):
        root = ctk.CTkScrollableFrame(self)
        root.pack(fill="both", expand=True, padx=14, pady=14)

        title = ctk.CTkLabel(
            root, text="Crow Gen", font=ctk.CTkFont(size=28, weight="bold")
        )
        title.pack(anchor="w", padx=14, pady=(12, 4))

        subtitle = ctk.CTkLabel(
            root,
            text="Local Hugging Face / Diffusers image generator. Models, cache, and outputs stay inside this repo.",
        )
        subtitle.pack(anchor="w", padx=14, pady=(0, 8))

        self.gpu_info_label = ctk.CTkLabel(
            root, text=self.get_gpu_info_text(), font=ctk.CTkFont(size=12)
        )
        self.gpu_info_label.pack(anchor="w", padx=16, pady=(0, 10))

        model_row = ctk.CTkFrame(root)
        model_row.pack(fill="x", padx=14, pady=6)

        ctk.CTkLabel(model_row, text="Installed Model").pack(side="left", padx=(8, 8))
        self.model_box = ctk.CTkComboBox(
            model_row,
            variable=self.model_var,
            values=[],
            width=460,
            command=self.on_model_selected,
        )
        self.model_box.pack(side="left", fill="x", expand=True, padx=8)

        self.refresh_button = ctk.CTkButton(
            model_row, text="Refresh", width=80, command=self.refresh_models
        )
        self.refresh_button.pack(side="left", padx=4)
        self.verify_button = ctk.CTkButton(
            model_row, text="Verify", width=80, command=self.start_verify_selected_model
        )
        self.verify_button.pack(side="left", padx=4)
        self.open_folder_button = ctk.CTkButton(
            model_row,
            text="Open Folder",
            width=100,
            command=self.open_selected_model_folder,
        )
        self.open_folder_button.pack(side="left", padx=4)
        self.load_button = ctk.CTkButton(
            model_row, text="Load", width=80, command=self.start_load_selected_model
        )
        self.load_button.pack(side="left", padx=4)
        self.unload_button = ctk.CTkButton(
            model_row, text="Unload", width=80, command=self.unload_model
        )
        self.unload_button.pack(side="left", padx=4)
        self.delete_button = ctk.CTkButton(
            model_row,
            text="Delete",
            width=80,
            fg_color="#8a1f1f",
            hover_color="#a82626",
            command=self.delete_selected_model,
        )
        self.delete_button.pack(side="left", padx=4)

        self.model_info_label = ctk.CTkLabel(
            root, text="No model selected", font=ctk.CTkFont(size=12)
        )
        self.model_info_label.pack(anchor="w", padx=22, pady=(0, 8))

        download_row = ctk.CTkFrame(root)
        download_row.pack(fill="x", padx=14, pady=6)

        ctk.CTkLabel(download_row, text="Hugging Face ID").pack(
            side="left", padx=(8, 8)
        )
        self.hf_entry = ctk.CTkEntry(download_row, textvariable=self.hf_model_var)
        self.hf_entry.pack(side="left", fill="x", expand=True, padx=8)
        self.check_button = ctk.CTkButton(
            download_row, text="Check Model", width=110, command=self.start_check_model
        )
        self.check_button.pack(side="left", padx=4)
        self.download_button = ctk.CTkButton(
            download_row, text="Download", width=100, command=self.start_download
        )
        self.download_button.pack(side="left", padx=4)
        self.cancel_download_button = ctk.CTkButton(
            download_row,
            text="Cancel Download",
            width=130,
            command=self.cancel_download,
        )
        self.cancel_download_button.pack(side="left", padx=4)

        hint = ctk.CTkLabel(
            root,
            text="Paste a Diffusers",
            font=ctk.CTkFont(size=12),
        )
        hint.pack(anchor="w", padx=22, pady=(0, 6))

        progress_row = ctk.CTkFrame(root)
        progress_row.pack(fill="x", padx=14, pady=(0, 6))

        self.progress_bar = ctk.CTkProgressBar(progress_row)
        self.progress_bar.pack(fill="x", expand=True, side="left", padx=10, pady=10)
        self.progress_bar.set(0)
        self.progress_label = ctk.CTkLabel(
            progress_row, text="Idle", width=360, anchor="w"
        )
        self.progress_label.pack(side="left", padx=(4, 10))

        self.check_result_box = ctk.CTkTextbox(root, height=120)
        self.check_result_box.pack(fill="x", padx=14, pady=(0, 10))
        self.check_result_box.insert("1.0", "Check results will appear here.")
        self.check_result_box.configure(state="disabled")

        prompt_frame = ctk.CTkFrame(root)
        prompt_frame.pack(fill="both", expand=True, padx=14, pady=8)

        ctk.CTkLabel(prompt_frame, text="Prompt").pack(
            anchor="w", padx=10, pady=(10, 0)
        )
        self.prompt_box = ctk.CTkTextbox(prompt_frame, height=150)
        self.prompt_box.pack(fill="both", expand=True, padx=10, pady=8)
        self.prompt_box.insert(
            "1.0",
            self.settings.get(
                "prompt",
                "a cinematic fantasy book cover, mysterious magical shop at night, highly detailed",
            ),
        )

        ctk.CTkLabel(prompt_frame, text="Negative Prompt").pack(
            anchor="w", padx=10, pady=(4, 0)
        )
        self.negative_box = ctk.CTkTextbox(prompt_frame, height=80)
        self.negative_box.pack(fill="x", padx=10, pady=(8, 12))
        self.negative_box.insert(
            "1.0",
            self.settings.get(
                "negative_prompt", "blurry, low quality, watermark, text"
            ),
        )

        history_row = ctk.CTkFrame(root)
        history_row.pack(fill="x", padx=14, pady=(0, 8))
        ctk.CTkLabel(history_row, text="Recent Prompts").pack(side="left", padx=(8, 8))
        history_values = self.prompt_history or ["<no history>"]
        self.history_box = ctk.CTkComboBox(
            history_row, values=history_values, width=600
        )
        self.history_box.set(history_values[0])
        self.history_box.pack(side="left", fill="x", expand=True, padx=8)
        self.use_prompt_button = ctk.CTkButton(
            history_row,
            text="Use Prompt",
            width=100,
            command=self.use_selected_history_prompt,
        )
        self.use_prompt_button.pack(side="left", padx=4)

        options = ctk.CTkFrame(root)
        options.pack(fill="x", padx=14, pady=8)
        self.add_labeled_entry(options, "Width", self.width_var, 90)
        self.add_labeled_entry(options, "Height", self.height_var, 90)
        self.add_labeled_entry(options, "Steps", self.steps_var, 90)
        self.add_labeled_entry(options, "CFG", self.cfg_var, 90)
        self.add_labeled_entry(options, "Seed", self.seed_var, 150)

        out_row = ctk.CTkFrame(root)
        out_row.pack(fill="x", padx=14, pady=8)
        ctk.CTkLabel(out_row, text="Output").pack(side="left", padx=(8, 8))
        ctk.CTkEntry(out_row, textvariable=self.output_var).pack(
            side="left", fill="x", expand=True, padx=8
        )
        ctk.CTkButton(out_row, text="Browse", width=100, command=self.pick_output).pack(
            side="left", padx=4
        )
        ctk.CTkButton(
            out_row, text="Open Output", width=100, command=self.open_output_folder
        ).pack(side="left", padx=4)

        name_row = ctk.CTkFrame(root)
        name_row.pack(fill="x", padx=14, pady=8)
        ctk.CTkLabel(name_row, text="Filename").pack(side="left", padx=(8, 8))
        ctk.CTkEntry(name_row, textvariable=self.filename_var).pack(
            side="left", fill="x", expand=True, padx=8
        )

        action_row = ctk.CTkFrame(root)
        action_row.pack(fill="x", padx=14, pady=(12, 8))
        self.generate_button = ctk.CTkButton(
            action_row, text="Generate", height=44, command=self.start_generation
        )
        self.generate_button.pack(side="left", fill="x", expand=True, padx=8, pady=8)

        self.status_label = ctk.CTkLabel(root, text="Ready")
        self.status_label.pack(anchor="w", padx=20, pady=(4, 12))

    def add_labeled_entry(self, parent, label, var, width):
        box = ctk.CTkFrame(parent)
        box.pack(side="left", padx=8, pady=8)
        ctk.CTkLabel(box, text=label).pack(anchor="w", padx=8, pady=(6, 0))
        ctk.CTkEntry(box, textvariable=var, width=width).pack(padx=8, pady=(2, 8))

    def cuda_is_usable(self) -> tuple[bool, str]:
        if not torch.cuda.is_available():
            return False, "CUDA not available"
        try:
            major, minor = torch.cuda.get_device_capability()
            sm = f"sm_{major}{minor}"
            arch_list = torch.cuda.get_arch_list()
            if arch_list and sm not in arch_list:
                return (
                    False,
                    f"CUDA device {sm} is not supported by this PyTorch build ({torch.__version__}). Install a newer PyTorch build, or use CPU with a tiny test model.",
                )
            # A tiny allocation catches broken CUDA installs early.
            _ = torch.empty((1,), device="cuda")
            return True, f"CUDA ready ({sm})"
        except Exception as e:
            return False, f"CUDA check failed: {e}"

    def get_device_choice(self) -> tuple[str, torch.dtype, str]:
        ok, reason = self.cuda_is_usable()
        if ok:
            return "cuda", torch.float16, reason
        return "cpu", torch.float32, reason

    def get_gpu_info_text(self) -> str:
        gpu_name = "No CUDA GPU"
        vram_text = "n/a"
        if torch.cuda.is_available():
            try:
                idx = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(idx)
                gpu_name = props.name
                total = getattr(props, "total_memory", 0)
                reserved = torch.cuda.memory_reserved(idx)
                allocated = torch.cuda.memory_allocated(idx)
                vram_text = f"allocated {format_bytes(allocated)} | reserved {format_bytes(reserved)} | total {format_bytes(total)}"
            except Exception:
                gpu_name = "CUDA GPU detected"
        device, _dtype, backend_reason = self.get_device_choice()
        return f"GPU: {gpu_name} | VRAM: {vram_text} | Torch: {torch.__version__} | Backend: {device.upper()} ({backend_reason})"

    def refresh_gpu_info(self):
        self.after(
            0, lambda: self.gpu_info_label.configure(text=self.get_gpu_info_text())
        )

    def set_status(self, text: str):
        self.after(0, lambda t=text: self.status_label.configure(text=t))

    def set_progress_text(self, text: str):
        self.after(0, lambda t=text: self.progress_label.configure(text=t))

    def set_progress_value(self, value: float):
        value = max(0.0, min(1.0, value))
        self.after(0, lambda v=value: self.progress_bar.set(v))

    def start_progress_indeterminate(self, text: str):
        def _go():
            self.progress_bar.configure(mode="indeterminate")
            self.progress_bar.start()
            self.progress_label.configure(text=text)

        self.after(0, _go)

    def stop_progress(self, text: str = "Idle"):
        def _go():
            try:
                self.progress_bar.stop()
            except Exception:
                pass
            self.progress_bar.configure(mode="determinate")
            self.progress_bar.set(0)
            self.progress_label.configure(text=text)

        self.after(0, _go)

    def set_check_result(self, text: str):
        def _go():
            self.check_result_box.configure(state="normal")
            self.check_result_box.delete("1.0", "end")
            self.check_result_box.insert("1.0", text)
            self.check_result_box.configure(state="disabled")

        self.after(0, _go)

    def update_history_ui(self):
        values = self.prompt_history or ["<no history>"]
        self.after(0, lambda vals=values: self.history_box.configure(values=vals))
        self.after(0, lambda val=values[0]: self.history_box.set(val))

    def add_prompt_history(self, prompt: str):
        prompt = prompt.strip()
        if not prompt:
            return
        if prompt in self.prompt_history:
            self.prompt_history.remove(prompt)
        self.prompt_history.insert(0, prompt)
        self.prompt_history = self.prompt_history[:PROMPT_HISTORY_LIMIT]
        self.update_history_ui()

    def use_selected_history_prompt(self):
        selected = self.history_box.get()
        if not selected or selected == "<no history>":
            return
        self.prompt_box.delete("1.0", "end")
        self.prompt_box.insert("1.0", selected)

    def update_ui_state(self):
        busy = (
            self.is_loading
            or self.is_generating
            or self.is_downloading
            or self.is_checking
            or self.is_verifying
        )
        selected = self.get_selected_model()
        selected_key = str(selected.path.resolve()) if selected else None
        selected_is_loaded = (
            selected_key is not None
            and selected_key == self.loaded_model_key
            and self.pipe is not None
        )

        can_load = (
            selected is not None
            and selected.compatible
            and not selected.incomplete
            and not busy
            and not selected_is_loaded
        )
        can_generate = selected_is_loaded and not busy
        can_unload = self.pipe is not None and not busy
        can_delete = selected is not None and not busy
        can_refresh = not busy
        can_download = not busy and bool(self.hf_model_var.get().strip())
        can_cancel = self.is_downloading
        can_check = not busy and bool(self.hf_model_var.get().strip())
        can_verify = selected is not None and not busy
        can_open_model_folder = selected is not None and not busy

        self.after(
            0,
            lambda: self.load_button.configure(
                state="normal" if can_load else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.generate_button.configure(
                state="normal" if can_generate else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.unload_button.configure(
                state="normal" if can_unload else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.delete_button.configure(
                state="normal" if can_delete else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.refresh_button.configure(
                state="normal" if can_refresh else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.download_button.configure(
                state="normal" if can_download else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.cancel_download_button.configure(
                state="normal" if can_cancel else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.check_button.configure(
                state="normal" if can_check else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.verify_button.configure(
                state="normal" if can_verify else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.open_folder_button.configure(
                state="normal" if can_open_model_folder else "disabled"
            ),
        )
        self.after(
            0,
            lambda: self.use_prompt_button.configure(
                state="normal" if self.prompt_history else "disabled"
            ),
        )

        info_text = "No model selected"
        if selected:
            status = "compatible" if selected.compatible else "not compatible"
            if selected.incomplete:
                status = "incomplete"
            loaded_suffix = " | LOADED" if selected_is_loaded else ""
            size_text = (
                f" | size {format_bytes(selected.size_bytes)}"
                if selected.size_bytes
                else ""
            )
            info_text = f"{selected.display_name} | {status}{size_text} | {selected.reason}{loaded_suffix}"
        self.after(0, lambda txt=info_text: self.model_info_label.configure(text=txt))

    def on_model_selected(self, _choice=None):
        self.save_settings()
        self.update_ui_state()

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
                "prompt_history": self.prompt_history,
            }
            SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    def torch_allows_bin_loading(self) -> bool:
        return parse_torch_version(torch.__version__) >= (2, 6, 0)

    def detect_model_kind(self, folder: Path) -> str:
        model_index = folder / "model_index.json"
        if not model_index.exists():
            return "unknown"
        try:
            data = json.loads(model_index.read_text(encoding="utf-8"))
            class_name = str(data.get("_class_name", "")).lower()
            if "flux" in class_name or "flux" in folder.name.lower():
                return "flux"
            if "pipeline" in class_name:
                return "diffusers"
            return "diffusers"
        except Exception:
            if "flux" in folder.name.lower():
                return "flux"
            return "diffusers"

    def read_model_id(self, folder: Path):
        marker = folder / MODEL_ID_FILE
        if marker.exists():
            model_id = marker.read_text(encoding="utf-8").strip()
            return model_id or None
        if "--" in folder.name:
            return folder_name_to_repo_id(folder.name)
        return None

    def gather_relative_files(self, folder: Path):
        files = []
        for p in folder.rglob("*"):
            if p.is_file():
                try:
                    files.append(p.relative_to(folder).as_posix())
                except Exception:
                    pass
        return files

    def calculate_path_size(self, path: Path) -> int:
        if path.is_file():
            try:
                return path.stat().st_size
            except Exception:
                return 0
        total = 0
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except Exception:
                    pass
        return total

    def assess_local_folder(self, folder: Path):
        incomplete = (folder / DOWNLOAD_MARKER).exists()
        if incomplete:
            return (
                "unknown",
                False,
                "Download is incomplete. Wait for it to finish or delete the model.",
                True,
            )

        model_index = folder / "model_index.json"
        if not model_index.exists():
            return (
                "unknown",
                False,
                "Missing model_index.json. Not a complete Diffusers model folder.",
                False,
            )

        kind = self.detect_model_kind(folder)
        rel_files = self.gather_relative_files(folder)
        has_safetensors = any(f.endswith(".safetensors") for f in rel_files)
        has_bin = any(f.endswith(".bin") for f in rel_files)

        if not has_safetensors and not has_bin:
            return kind, False, "No model weight files found.", False

        if has_bin and not has_safetensors and not self.torch_allows_bin_loading():
            return (
                kind,
                False,
                f"This model uses .bin weights. Your torch {torch.__version__} blocks loading them. Upgrade torch to >= 2.6 or use a safetensors model.",
                False,
            )

        return kind, True, "Ready to load.", False

    def assess_download_candidate(self, repo_id: str, filenames):
        if "model_index.json" not in filenames:
            return (
                False,
                "This repo does not contain model_index.json, so it does not look like a full Diffusers text-to-image model.",
            )

        has_safetensors = any(name.endswith(".safetensors") for name in filenames)
        has_bin = any(name.endswith(".bin") for name in filenames)

        if has_bin and not has_safetensors and not self.torch_allows_bin_loading():
            return (
                False,
                f"This repo appears to use .bin weights only. Your torch {torch.__version__} blocks loading them. Upgrade torch to >= 2.6 or choose a safetensors model.",
            )

        return True, "Looks usable."

    def check_repo_remote(self, repo_id: str):
        api = HfApi()
        info = api.model_info(repo_id=repo_id)
        siblings = info.siblings or []
        filenames = [s.rfilename for s in siblings if getattr(s, "rfilename", None)]
        total_size = 0
        for s in siblings:
            size = getattr(s, "size", None)
            if isinstance(size, int):
                total_size += size

        ok, reason = self.assess_download_candidate(repo_id, filenames)
        pipe_guess = "Unknown"
        if (
            any("flux" in name.lower() for name in filenames)
            or "flux" in repo_id.lower()
        ):
            pipe_guess = "FLUX"
        elif "model_index.json" in filenames:
            pipe_guess = "Diffusers"

        checks = [
            f"Repository: {repo_id}",
            "✓ Repository exists",
            f"✓ model_index.json: {'yes' if 'model_index.json' in filenames else 'no'}",
            f"✓ text-to-image repo guess: {pipe_guess}",
            f"✓ safetensors present: {'yes' if any(name.endswith('.safetensors') for name in filenames) else 'no'}",
            f"✓ .bin weights present: {'yes' if any(name.endswith('.bin') for name in filenames) else 'no'}",
            f"✓ estimated download size: {format_bytes(total_size) if total_size else 'unknown'}",
            f"✓ torch version: {torch.__version__}",
            f"✓ CUDA available: {'yes' if torch.cuda.is_available() else 'no'}",
            f"Result: {'COMPATIBLE' if ok else 'NOT COMPATIBLE'}",
            f"Reason: {reason}",
        ]
        return ok, "\n".join(checks)

    def verify_local_model(self, model: ModelInfo):
        lines = [
            f"Model: {model.model_id or model.path.name}",
            f"Path: {model.path}",
            f"Kind: {model.kind}",
            f"Size: {format_bytes(self.calculate_path_size(model.path))}",
        ]
        if model.source == "single_file":
            exists = model.path.exists()
            lines.append(f"Single-file checkpoint exists: {'yes' if exists else 'no'}")
            lines.append("Result: READY" if exists else "Result: NOT READY")
            return "\n".join(lines)

        model_index = model.path / "model_index.json"
        lines.append(f"model_index.json: {'yes' if model_index.exists() else 'no'}")
        for d in ["scheduler", "tokenizer", "vae"]:
            lines.append(f"{d}/: {'yes' if (model.path / d).exists() else 'no'}")
        rel_files = self.gather_relative_files(model.path)
        lines.append(
            f"safetensors files: {sum(1 for f in rel_files if f.endswith('.safetensors'))}"
        )
        lines.append(f"bin files: {sum(1 for f in rel_files if f.endswith('.bin'))}")
        lines.append(f"Compatible: {'yes' if model.compatible else 'no'}")
        lines.append(f"Reason: {model.reason}")
        lines.append(
            "Result: READY"
            if model.compatible and not model.incomplete
            else "Result: NOT READY"
        )
        return "\n".join(lines)

    def scan_models(self):
        found = []
        for p in sorted(MODELS_DIR.glob("*.safetensors")):
            found.append(
                ModelInfo(
                    f"{p.name}  [SDXL checkpoint]",
                    p,
                    "sdxl_single",
                    "single_file",
                    None,
                    True,
                    "Ready to load.",
                    False,
                    self.calculate_path_size(p),
                )
            )

        for p in sorted(MODELS_DIR.iterdir()):
            if not p.is_dir():
                continue
            if p.name.startswith(".hf_") or p.name.startswith(".cache"):
                continue
            has_marker = (p / DOWNLOAD_MARKER).exists()
            has_model_index = (p / "model_index.json").exists()
            if not has_marker and not has_model_index:
                continue

            model_id = self.read_model_id(p)
            kind, compatible, reason, incomplete = self.assess_local_folder(p)
            name = model_id or p.name
            label = (
                "Incomplete"
                if incomplete
                else ("FLUX" if kind == "flux" else "Diffusers")
            )
            found.append(
                ModelInfo(
                    f"{name} [{label}]",
                    p,
                    kind,
                    "folder",
                    model_id,
                    compatible,
                    reason,
                    incomplete,
                    self.calculate_path_size(p),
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
        self.refresh_gpu_info()
        self.update_ui_state()

    def get_selected_model(self):
        selected = self.model_var.get()
        for model in self.models:
            if model.display_name == selected:
                return model
        return None

    def pick_output(self):
        folder = filedialog.askdirectory()
        if folder:
            self.output_var.set(folder)
            self.save_settings()

    def open_output_folder(self):
        try:
            os.startfile(self.output_var.get())
        except Exception as e:
            messagebox.showerror("Open Output", str(e))

    def open_selected_model_folder(self):
        model = self.get_selected_model()
        if model is None:
            return
        try:
            path = model.path.parent if model.path.is_file() else model.path
            os.startfile(str(path))
        except Exception as e:
            messagebox.showerror("Open Folder", str(e))

    def delete_path(self, path: Path):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=False)
        elif path.exists():
            path.unlink()

    def delete_selected_model(self):
        model = self.get_selected_model()
        if model is None:
            messagebox.showerror("Delete model", "No model selected.")
            return
        prompt_name = model.model_id or model.path.name
        if not messagebox.askyesno(
            "Delete model",
            f"Delete '{prompt_name}' and all local data?\n\nThis cannot be undone.",
        ):
            return
        try:
            if self.loaded_model_key == str(model.path.resolve()):
                self.unload_model()
            self.delete_path(model.path)
            self.set_status(f"Deleted: {prompt_name}")
            self.refresh_models()
        except Exception as e:
            messagebox.showerror("Delete failed", str(e))

    def start_verify_selected_model(self):
        model = self.get_selected_model()
        if model is None:
            messagebox.showerror("Verify model", "No model selected.")
            return
        self.is_verifying = True
        self.update_ui_state()
        self.start_progress_indeterminate("Verifying model...")
        threading.Thread(target=self.verify_selected_model_worker, daemon=True).start()

    def verify_selected_model_worker(self):
        try:
            model = self.get_selected_model()
            if model is None:
                raise RuntimeError("No model selected.")
            report = self.verify_local_model(model)
            self.set_check_result(report)
            self.set_status("Verification complete")
            self.stop_progress("Verification complete")
        except Exception as e:
            err = str(e)
            self.stop_progress("Verification failed")
            self.after(
                0, lambda err=err: messagebox.showerror("Verification failed", err)
            )
        finally:
            self.is_verifying = False
            self.after(0, self.update_ui_state)

    def unload_model(self):
        try:
            self.pipe = None
            self.loaded_model_key = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.set_status("Model unloaded")
            self.refresh_gpu_info()
        finally:
            self.update_ui_state()

    def start_load_selected_model(self):
        model = self.get_selected_model()
        if model is None:
            messagebox.showerror("Load model", "No model selected.")
            return
        if not model.compatible or model.incomplete:
            messagebox.showerror("Load model", model.reason)
            return
        self.is_loading = True
        self.update_ui_state()
        self.start_progress_indeterminate("Loading model...")
        threading.Thread(target=self.load_selected_model_worker, daemon=True).start()

    def load_selected_model_worker(self):
        try:
            model = self.get_selected_model()
            if model is None:
                raise RuntimeError("No model selected.")
            pipe = self.load_pipeline(model)
            self.pipe = pipe
            self.loaded_model_key = str(model.path.resolve())
            self.set_status(f"Loaded: {model.model_id or model.path.name}")
            self.stop_progress("Model loaded")
            self.refresh_gpu_info()
        except Exception as e:
            err = str(e)
            self.stop_progress("Load failed")
            self.set_status("Load failed")
            self.after(0, lambda err=err: messagebox.showerror("Load failed", err))
        finally:
            self.is_loading = False
            self.after(0, self.update_ui_state)

    def load_pipeline(self, model: ModelInfo):
        target_key = str(model.path.resolve())
        if self.pipe is not None and self.loaded_model_key == target_key:
            return self.pipe
        if self.pipe is not None and self.loaded_model_key != target_key:
            self.unload_model()
        device, dtype, backend_reason = self.get_device_choice()
        self.set_status(f"Loading on {device.upper()}: {backend_reason}")

        if model.kind == "flux":
            if device == "cuda":
                pipe = FluxPipeline.from_pretrained(
                    str(model.path), torch_dtype=torch.bfloat16, local_files_only=True
                )
                pipe.enable_model_cpu_offload()
                return pipe
            pipe = FluxPipeline.from_pretrained(
                str(model.path), torch_dtype=torch.float32, local_files_only=True
            )
            return pipe.to("cpu")

        if model.kind == "sdxl_single":
            pipe = StableDiffusionXLPipeline.from_single_file(
                str(model.path), torch_dtype=dtype, use_safetensors=True
            )
            return pipe.to(device)

        pipe = DiffusionPipeline.from_pretrained(
            str(model.path), torch_dtype=dtype, local_files_only=True
        )
        return pipe.to(device)

    def start_check_model(self):
        repo_id = self.hf_model_var.get().strip()
        if not repo_id or "/" not in repo_id:
            messagebox.showerror(
                "Invalid model ID",
                "Use a Hugging Face ID like stabilityai/stable-diffusion-xl-base-1.0",
            )
            return
        self.is_checking = True
        self.update_ui_state()
        self.start_progress_indeterminate("Checking repo...")
        threading.Thread(target=self.check_model_worker, daemon=True).start()

    def check_model_worker(self):
        repo_id = self.hf_model_var.get().strip()
        try:
            ok, report = self.check_repo_remote(repo_id)
            self.set_check_result(report)
            self.set_status("Model check complete")
            self.stop_progress("Check complete")
            if not ok:
                self.after(
                    0,
                    lambda: messagebox.showwarning(
                        "Model check",
                        "This model does not look compatible.\nSee the check results box for details.",
                    ),
                )
        except Exception as e:
            err = str(e)
            self.set_check_result(f"Check failed for {repo_id}\n\n{err}")
            self.stop_progress("Check failed")
            self.after(0, lambda err=err: messagebox.showerror("Check failed", err))
        finally:
            self.is_checking = False
            self.after(0, self.update_ui_state)

    def cancel_download(self):
        if not self.is_downloading:
            return
        self.download_cancel_requested = True
        self.set_status("Cancelling download...")
        self.set_progress_text("Cancelling...")

    def start_download(self):
        repo_id = self.hf_model_var.get().strip()
        if not repo_id or "/" not in repo_id:
            messagebox.showerror(
                "Invalid model ID",
                "Use a Hugging Face ID like stabilityai/stable-diffusion-xl-base-1.0",
            )
            return
        self.is_downloading = True
        self.download_cancel_requested = False
        self.update_ui_state()
        self.set_progress_value(0)
        self.set_progress_text("Checking repo...")
        threading.Thread(target=self.download_model_worker, daemon=True).start()

    def download_model_worker(self):
        repo_id = self.hf_model_var.get().strip()
        target_dir = MODELS_DIR / repo_id_to_folder_name(repo_id)
        api = HfApi()
        try:
            self.set_status(f"Checking: {repo_id}")

            if target_dir.exists() and (target_dir / DOWNLOAD_MARKER).exists():
                raise RuntimeError(
                    "This model folder exists but is incomplete.\n\nDelete it from the app, or delete the folder and download again."
                )
            if target_dir.exists() and not (target_dir / DOWNLOAD_MARKER).exists():
                raise RuntimeError("That model already exists in your models folder.")

            info = api.model_info(repo_id=repo_id)
            siblings = info.siblings or []
            filenames = [s.rfilename for s in siblings if getattr(s, "rfilename", None)]
            total_size = sum(getattr(s, "size", 0) or 0 for s in siblings)

            ok, reason = self.assess_download_candidate(repo_id, filenames)
            if not ok:
                raise RuntimeError(reason)

            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / DOWNLOAD_MARKER).write_text("incomplete", encoding="utf-8")
            (target_dir / MODEL_ID_FILE).write_text(repo_id, encoding="utf-8")

            total = len(filenames)
            if total == 0:
                raise RuntimeError("No files were found in that repo.")

            downloaded_est = 0
            for idx, s in enumerate(siblings, start=1):
                filename = getattr(s, "rfilename", None)
                if not filename:
                    continue
                if self.download_cancel_requested:
                    raise RuntimeError("Download cancelled by user.")
                size = getattr(s, "size", 0) or 0
                self.set_status(f"Downloading {repo_id} ({idx}/{total})")
                speed_hint = (
                    f"{format_bytes(downloaded_est)} / {format_bytes(total_size)}"
                    if total_size
                    else f"{idx}/{total} files"
                )
                self.set_progress_text(f"{idx}/{total}: {filename} | {speed_hint}")
                self.set_progress_value((idx - 1) / total)

                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=str(target_dir),
                    cache_dir=str(HF_CACHE_DIR),
                    force_download=False,
                    local_files_only=False,
                )

                downloaded_est += size
                self.set_progress_value(idx / total)
                if total_size:
                    self.set_progress_text(
                        f"{idx}/{total}: {filename} | {format_bytes(min(downloaded_est, total_size))} / {format_bytes(total_size)}"
                    )

            marker = target_dir / DOWNLOAD_MARKER
            if marker.exists():
                marker.unlink()

            kind, compatible, local_reason, incomplete = self.assess_local_folder(
                target_dir
            )
            if incomplete:
                raise RuntimeError("Download finished in an incomplete state.")
            if not compatible:
                raise RuntimeError(local_reason)

            self.set_status(f"Downloaded: {repo_id}")
            self.stop_progress("Download finished")
            self.save_settings()

            def _finish():
                self.refresh_models()
                for m in self.models:
                    if m.path.resolve() == target_dir.resolve():
                        self.model_var.set(m.display_name)
                        break
                self.update_ui_state()

            self.after(0, _finish)
        except Exception as e:
            err = str(e)
            if target_dir.exists():
                try:
                    shutil.rmtree(target_dir)
                except Exception:
                    pass
            if err == "Download cancelled by user.":
                self.set_status("Download cancelled")
                self.stop_progress("Download cancelled")
            else:
                self.set_status("Download failed")
                self.stop_progress("Download failed")
                self.after(
                    0, lambda err=err: messagebox.showerror("Download failed", err)
                )
            self.after(0, self.refresh_models)
        finally:
            self.is_downloading = False
            self.download_cancel_requested = False
            self.after(0, self.update_ui_state)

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
        if cfg < 0:
            raise ValueError("CFG cannot be negative.")
        return width, height, steps, cfg

    def start_generation(self):
        selected = self.get_selected_model()
        if self.is_downloading:
            messagebox.showerror(
                "Generate",
                "A model is still downloading. Wait for it to finish or cancel the download.",
            )
            return
        if selected is None:
            messagebox.showerror("Generate", "No model selected.")
            return
        if not selected.compatible or selected.incomplete:
            messagebox.showerror("Generate", selected.reason)
            return
        if self.pipe is None or self.loaded_model_key != str(selected.path.resolve()):
            messagebox.showerror("Generate", "Load the selected model first.")
            return
        self.is_generating = True
        self.update_ui_state()
        self.start_progress_indeterminate("Generating image...")
        threading.Thread(target=self.generate_image_worker, daemon=True).start()

    def generate_image_worker(self):
        try:
            model = self.get_selected_model()
            if model is None:
                raise RuntimeError("No model selected.")
            prompt = self.prompt_box.get("1.0", "end").strip()
            negative_prompt = self.negative_box.get("1.0", "end").strip()
            if not prompt:
                raise RuntimeError("Prompt is empty.")
            width, height, steps, cfg = self.validate_generation_settings()
            seed_text = self.seed_var.get().strip()
            seed = (
                random.randint(0, 2**32 - 1)
                if seed_text.lower() in ("", "random", "rand")
                else int(seed_text)
            )
            output_dir = Path(self.output_var.get())
            output_dir.mkdir(parents=True, exist_ok=True)
            base_name = clean_filename(self.filename_var.get())
            outfile = output_dir / f"{base_name}_{seed}.png"

            self.add_prompt_history(prompt)
            self.save_settings()
            self.set_status(f"Generating image with seed {seed}...")

            device, _dtype, _backend_reason = self.get_device_choice()
            gen_device = "cuda" if device == "cuda" and model.kind != "flux" else "cpu"

            if model.kind == "flux":
                generator = torch.Generator("cpu").manual_seed(seed)
                image = self.pipe(
                    prompt=prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    generator=generator,
                ).images[0]
            else:
                generator = torch.Generator(gen_device).manual_seed(seed)
                image = self.pipe(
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
            self.stop_progress("Image saved")
            self.refresh_gpu_info()
        except Exception as e:
            err = str(e)
            self.set_status("Generation failed")
            self.stop_progress("Generation failed")
            self.after(
                0, lambda err=err: messagebox.showerror("Generation failed", err)
            )
        finally:
            self.is_generating = False
            self.after(0, self.update_ui_state)


if __name__ == "__main__":
    app = LocalImageGenerator()
    app.mainloop()
