# -*- mode: python ; coding: utf-8 -*-
import os
import tomllib

# Inject version from pyproject.toml; generated outside src/ so dev runs never pick up a stale version
with open(os.path.join(SPECPATH, 'pyproject.toml'), 'rb') as f:
    version = tomllib.load(f)['project']['version']
version_dir = os.path.join(workpath, 'version')
os.makedirs(version_dir, exist_ok=True)
with open(os.path.join(version_dir, '_version.py'), 'w') as f:
    f.write(f'__version__ = {version!r}\n')

a = Analysis(
    ['src/d_hydra.py'],
    pathex=[version_dir],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='d_hydra',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
