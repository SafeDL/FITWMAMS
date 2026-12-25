"""Verify a locally installed upstream release against its source catalog."""

import hashlib
import json
import os

from tools.artifact_paths import PROJECT_ROOT as ROOT


def tree_digest(root, *, worktree=False):
    """Hash directory structure, exact file contents, and symlink targets deterministically."""
    digest = hashlib.sha256()
    files = total = links = 0

    def walk(path, name):
        nonlocal files, total, links
        if path.is_symlink():
            item = ("link", name, os.readlink(path))
            links += 1
        elif path.is_dir():
            item = ("directory", name)
        elif path.is_file():
            content = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    content.update(block)
                    size += len(block)
            item = ("file", name, size, content.hexdigest())
            files += 1
            total += size
        else:
            raise ValueError(f"Expected only regular files, directories and links in {path}")
        digest.update(json.dumps(item, ensure_ascii=True, separators=(",", ":")).encode() + b"\n")
        if item[0] == "directory":
            for child in sorted(path.iterdir(), key=lambda p: p.name):
                if worktree and path == root and child.name == ".git":
                    continue
                if worktree and child.name.endswith(".egg-info") and child.is_dir():
                    continue
                if (
                    worktree
                    and child.name == "__pycache__"
                    and child.is_dir()
                    and all(f.is_file() and f.suffix == ".pyc" for f in child.iterdir())
                ):
                    continue
                walk(child, f"{name}/{child.name}" if name else child.name)

    walk(root, "")
    return {"files": files, "file_bytes": total, "internal_symlinks": links, "tree_sha256": digest.hexdigest()}


def verify_upstream_checkout(name, commit):
    """Verify the pinned release identity and the retained runtime tree."""
    catalog = json.loads((ROOT / "external_resources/upstream_code/checkouts.json").read_text())
    release = catalog[name]
    path = ROOT / release["project_path"]
    # CaRL's nuPlan README dropped the retired data-protocol link only.
    trees = [release["installed_worktree"]]
    if "without_retired_readme_link" in release:
        trees.append(release["without_retired_readme_link"])
    if release["commit"] != commit or tree_digest(path, worktree=True) not in trees:
        raise ValueError(f"Unexpected upstream release contents at {path}")
    if "local_patch" in release:
        patch = ROOT / release["local_patch"]
        if hashlib.sha256(patch.read_bytes()).hexdigest() != release["patch_sha256"]:
            raise ValueError(f"Unexpected upstream patch contents at {patch}")
    return commit


if __name__ == "__main__":
    catalog = json.loads((ROOT / "external_resources/upstream_code/checkouts.json").read_text())
    for name, release in catalog.items():
        print(name, verify_upstream_checkout(name, release["commit"]))
