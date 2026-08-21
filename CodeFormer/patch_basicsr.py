"""
patch_basicsr.py
=================
Fixes a known incompatibility: newer torchvision removed
`functional_tensor`, but basicsr still imports from it.

Run this once after any `basicsr` install/reinstall:
    python patch_basicsr.py
"""

import glob

paths = glob.glob("../venv/Lib/site-packages/basicsr/data/degradations.py")
paths += glob.glob("venv/Lib/site-packages/basicsr/data/degradations.py")
paths += glob.glob("**/site-packages/basicsr/data/degradations.py", recursive=True)

patched_any = False
seen = set()

for path in paths:
    if path in seen:
        continue
    seen.add(path)

    with open(path, "r") as f:
        content = f.read()

    new_content = content.replace(
        "from torchvision.transforms.functional_tensor import rgb_to_grayscale",
        "from torchvision.transforms.functional import rgb_to_grayscale",
    )

    if new_content != content:
        with open(path, "w") as f:
            f.write(new_content)
        print("Patched:", path)
        patched_any = True
    else:
        print("No change needed:", path)

if not patched_any:
    print("\nWARNING: nothing was patched. The file may not exist yet, or the path is wrong.")
    print("Try running this from inside the CodeFormer folder.")