#!/usr/bin/env python3
"""Atalho: python run_analysis.py --config config.json --out figuras/"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attnscope.cli import main
sys.exit(main())
