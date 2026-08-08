# Publish this folder on GitHub

## Before uploading

Use a fresh copy of this public folder, not a configured mining folder. Run:

```bash
python3 release_audit.py
```

It must end with `PASS`. Also confirm that `.htk_fleet.env`, `state`, logs, and
virtual environments are absent.

## Easiest browser method

1. Sign in to GitHub and choose **New repository**.
2. Name it `hashtoken-vast-miner`.
3. Choose **Public**.
4. Do not add another README, license, or `.gitignore`; they already exist.
5. Create the repository.
6. Choose **uploading an existing file** or **Add file → Upload files**.
7. Drag the contents of this folder into the upload area.
8. Confirm `.htk_fleet.env`, `state`, `.venv-controller`, `.venv-validation`,
   and `__pycache__` are not present.
9. Commit the upload.

## Command-line method

From inside this folder:

```bash
git init
git add .
git status
git commit -m "Initial open-source release"
git branch -M main
git remote add origin https://github.com/YOUR_NAME/hashtoken-vast-miner.git
git push -u origin main
```

Read `git status` before committing. If a secret was committed, deleting it in
a later commit is not enough: revoke/rotate it and remove it from Git history.
