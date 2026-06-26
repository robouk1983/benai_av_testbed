import glob, os, py_compile, sys

# Search both conda and standard Python paths
patterns = [
    '/opt/conda/lib/python*/site-packages/LangSegment/LangSegment.py',
    '/usr/local/lib/python*/site-packages/LangSegment/LangSegment.py',
    f'{sys.prefix}/lib/python*/site-packages/LangSegment/LangSegment.py',
]

matches = []
for p in patterns:
    matches.extend(glob.glob(p))

if not matches:
    raise FileNotFoundError(f"LangSegment.py not found. Python prefix: {sys.prefix}")

f = matches[0]
print(f"Found LangSegment at: {f}")

patch = (
    "\n\ndef setLangfilters(langs):\n    LangSegment.Langfilters = langs\n"
    "\n\ndef getLangfilters():\n    return LangSegment.Langfilters\n"
    "\n\ndef setfilters(langs):\n    LangSegment.Langfilters = langs\n"
    "\n\ndef getfilters():\n    return LangSegment.Langfilters\n"
)
with open(f, 'a') as fp:
    fp.write(patch)

pycache = os.path.join(os.path.dirname(f), '__pycache__')
for pyc in glob.glob(os.path.join(pycache, 'LangSegment.*.pyc')):
    os.remove(pyc)
    print(f"Removed cache: {pyc}")

py_compile.compile(f)
print(f"LangSegment patched and recompiled: {f}")

# Patch gpt-sovits-python missing typing import
patch_path = "/usr/local/lib/python3.11/site-packages/gpt_sovits_python/AR/modules/patched_mha_with_cache.py"
with open(patch_path, 'r') as f:
    content = f.read()
if 'from typing import Tuple' not in content:
    with open(patch_path, 'w') as f:
        f.write('from typing import Tuple, Optional, List, Dict, Union\n' + content)
    print(f"Patched {patch_path}")

    pycache = os.path.join(os.path.dirname(patch_path), '__pycache__')
for pyc in glob.glob(os.path.join(pycache, 'patched_mha_with_cache*.pyc')):
    os.remove(pyc)
    print(f"Removed cache: {pyc}")
py_compile.compile(patch_path)
print(f"Recompiled: {patch_path}")