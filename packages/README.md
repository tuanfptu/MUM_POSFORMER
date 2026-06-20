# Packages Directory

Local archives for GPU upload live here and are ignored by Git.

Recommended archive:

```text
packages/crohme_gpu_bundle.zip
```

Create it with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/package_gpu_bundle.ps1
```

or:

```bash
python scripts/package_gpu_bundle.py
```

Do not commit generated zip files to GitHub.
