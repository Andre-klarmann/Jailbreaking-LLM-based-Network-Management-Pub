#!/usr/bin/env python3
"""Atalho: sudo python run_controller.py --config experiments/qwen3_8b_controlador.json --episodio ataque_paim
Sem root/Mininet, acrescente --fake (usa FakeNet)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attnscope.netcontrol import main
sys.exit(main())
