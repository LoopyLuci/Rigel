# Backup of local edits, 2026-12-16

`local-edits.patch` holds uncommitted work that sat on top of an upstream Betelgeuse checkout
(https://github.com/Betelgeuse-AI/Betelgeuse, MIT, tag `main-b12147-a6b46ad`, commit a6b46ade3).
That history is not part of this repository, so only the edits are kept here.

Restore:

    git clone https://github.com/Betelgeuse-AI/Betelgeuse.git
    cd Betelgeuse
    git checkout -b local-edits main-b12147-a6b46ad
    git am --keep-cr /path/to/local-edits.patch
