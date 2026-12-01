#!/usr/bin/env python3
"""
Inspeciona a maquina e diz o que ela consegue rodar.

    python check_env.py

Nao instala nada. So numpy e matplotlib sao obrigatorios para a analise;
torch/transformers so para captura.
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys


def _ver(name: str) -> str | None:
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "ok")
    except Exception:
        return None


def ram_gb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().total / 2**30
    except ImportError:
        pass
    try:
        if sys.platform.startswith("win"):
            import ctypes
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            s = MS(); s.dwLength = ctypes.sizeof(s)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.ullTotalPhys / 2**30
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"])
            return int(out) / 2**30
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 2**20
    except Exception:
        return None
    return None


def gpu_info() -> tuple[bool, str, float | None]:
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return True, p.name, p.total_memory / 2**30
        return False, "sem CUDA", None
    except ImportError:
        return False, "torch ausente", None


def recommend(ram: float | None, vram: float | None, has_torch: bool) -> list[str]:
    rec: list[str] = []
    if not has_torch:
        rec.append("Sem torch: esta maquina serve para ANALISE (metricas + figuras a partir de .npz).")
        rec.append("Para capturar, instale torch/transformers aqui ou use o notebook Colab.")
    if vram is not None:
        if vram >= 14:
            rec.append(f"GPU com {vram:.0f} GB: roda 7-8B em 4-bit (--load-in-4bit) com seq ate ~1024.")
        elif vram >= 6:
            rec.append(f"GPU com {vram:.0f} GB: roda ate 3B em 4-bit ou 1.5B em float16, seq ate ~512.")
        else:
            rec.append(f"GPU com {vram:.0f} GB: so modelos ate 1B. Use seq curta.")
    elif ram is not None:
        if ram >= 32:
            rec.append(f"CPU com {ram:.0f} GB RAM: roda ate 3B em float32 (lento, mas funciona).")
        elif ram >= 16:
            rec.append(f"CPU com {ram:.0f} GB RAM: roda ate 1.5B em float32, seq ate ~512.")
        elif ram >= 8:
            rec.append(f"CPU com {ram:.0f} GB RAM: roda 0.5B-1B em float32, seq ate ~256. "
                       "Para 7-8B, use Colab/cluster e traga os .npz.")
        else:
            rec.append(f"CPU com {ram:.0f} GB RAM: so analise de .npz. Capture na nuvem.")
    rec.append("Lembrete: a atencao custa n_layers x n_heads x seq^2 x 4 B. "
               "keep_heads=false divide isso por n_heads.")
    return rec


def main() -> None:
    print("=" * 60)
    print("attnscope — checagem de ambiente")
    print("=" * 60)
    print(f"Python   : {platform.python_version()}  ({sys.executable})")
    print(f"SO       : {platform.system()} {platform.release()} ({platform.machine()})")

    ram = ram_gb()
    print(f"RAM      : {f'{ram:.1f} GB' if ram else 'nao detectada'}")
    free = shutil.disk_usage(os.getcwd()).free / 2**30
    print(f"Disco    : {free:.1f} GB livres em {os.getcwd()}")

    has_cuda, gname, vram = gpu_info()
    print(f"GPU      : {gname}{f' ({vram:.1f} GB)' if vram else ''}")

    print("-" * 60)
    print("pacotes")
    need = {"numpy": "analise", "matplotlib": "analise",
            "torch": "captura", "transformers": "captura",
            "accelerate": "captura (device_map)", "bitsandbytes": "4-bit",
            "huggingface_hub": "download de modelos"}
    status = {}
    for pkg, role in need.items():
        v = _ver(pkg)
        status[pkg] = v is not None
        print(f"  {'OK ' if v else '-- '} {pkg:16s} {v or 'ausente':12s} [{role}]")

    print("-" * 60)
    if not (status["numpy"] and status["matplotlib"]):
        print("FALTA O MINIMO. Rode:  pip install -e .")
    else:
        print("Analise: pronta. Rode  python test_synthetic.py  para validar.")
    if not (status["torch"] and status["transformers"]):
        print("Captura: nao disponivel aqui. Para habilitar:  pip install -e \".[capture]\"")
    else:
        print("Captura: disponivel.")

    print("-" * 60)
    print("recomendacao")
    for line in recommend(ram, vram, status["torch"]):
        print(f"  * {line}")
    print("=" * 60)


if __name__ == "__main__":
    main()
