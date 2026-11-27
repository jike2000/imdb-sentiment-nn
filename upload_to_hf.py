import os
from pathlib import Path

from huggingface_hub import HfApi


MODEL_DIR = Path(__file__).resolve().parent / "model"
ARTIFACTS = ["model.pt", "vectorizer.pkl", "config.json", "metrics.json", "README.md"]


def main():
    repo_id = os.environ.get("HF_REPO_ID", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not repo_id or not token:
        raise SystemExit("Set the GitHub Actions variable HF_REPO_ID and repository secret HF_TOKEN.")

    missing = [name for name in ARTIFACTS if not (MODEL_DIR / name).is_file()]
    if missing:
        raise SystemExit(f"Missing training artifacts: {', '.join(missing)}")

    api = HfApi(token=token)
    repo_url = api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    source_commit = os.environ.get("GITHUB_SHA", "")
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=MODEL_DIR,
        allow_patterns=ARTIFACTS,
        commit_message=f"Publish IMDb sentiment model from {source_commit[:7]}".rstrip(),
    )
    print(f"Published {len(ARTIFACTS)} files to {repo_url}")
    print(f"Model revision: {commit.oid}")


if __name__ == "__main__":
    main()
