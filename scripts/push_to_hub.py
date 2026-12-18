"""Upload a folder written by ``scripts/export_hf.py`` to a Hugging Face model repository.

Creates the repository if it does not exist (private unless ``--public``) and uploads the folder in one commit.
Authentication is whatever ``huggingface_hub`` finds (``huggingface-cli login`` or ``HF_TOKEN``); this script
never reads, prints or stores a token. Run ``python scripts/export_hf.py --check FOLDER`` first.

Usage: python scripts/push_to_hub.py --folder outputs/hf/opview-30k --repo-id OWNER/NAME [--public]
           [--revision BRANCH]
"""
from __future__ import annotations

import argparse
from pathlib import Path


def push(folder: Path, repo_id: str, private: bool = True, revision: str | None = None) -> str:
    """Create ``repo_id`` if needed and upload ``folder``; returns the commit URL."""
    from huggingface_hub import HfApi

    if not (folder / "config.json").is_file() or not (folder / "README.md").is_file():
        raise FileNotFoundError(f"{folder} is not a folder of scripts/export_hf.py (config.json, README.md)")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    if revision is not None:
        api.create_branch(repo_id, branch=revision, repo_type="model", exist_ok=True)
    commit = api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type="model", revision=revision,
                               commit_message=f"Upload {folder.name}")
    return str(commit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--repo-id", required=True)
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument("--private", dest="private", action="store_true", default=True,
                            help="create the repository private (default)")
    visibility.add_argument("--public", dest="private", action="store_false")
    parser.add_argument("--revision", help="branch to upload to (created if absent; default main)")
    args = parser.parse_args()
    print(push(args.folder, args.repo_id, args.private, args.revision), flush=True)


if __name__ == "__main__":
    main()
