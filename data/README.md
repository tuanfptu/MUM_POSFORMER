# Data Directory

This directory is intentionally ignored by Git.

Expected layout:

```text
data/CROHME/train/img
data/CROHME/train/symLg
data/CROHME/train/caption.txt

data/CROHME/2014/img
data/CROHME/2014/symLg
data/CROHME/2014/caption.txt

data/CROHME/2016/img
data/CROHME/2016/symLg
data/CROHME/2016/caption.txt

data/CROHME/2019/img
data/CROHME/2019/symLg
data/CROHME/2019/caption.txt
```

Use `scripts/prepare_local_data.ps1` on the local Windows machine to copy data
from the current PosFormer inspection folder.
