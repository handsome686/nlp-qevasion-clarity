"""通过 GitHub Git Data API 上传仓库内容。

为什么要这个脚本：本机到 github.com 的 git 端点（443 上的 git-http）经代理不断被
reset / 502，但 api.github.com 是通的。所以绕开 git push，直接用 REST 建 blob ->
tree -> commit -> ref，效果与 push 等价。

用法：
    python src/push_via_api.py                # 上传 git ls-files 列出的全部文件
    python src/push_via_api.py --dry-run      # 只打印要传什么

凭据从 Windows 凭据管理器取（git credential fill），不落盘。
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

OWNER = "handsome686"
REPO = "nlp-qevasion-clarity"
API = "https://api.github.com"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_token():
    """从 git 凭据管理器拿 GitHub token。"""
    inp = "protocol=https\nhost=github.com\n\n"
    out = subprocess.run(
        ["git", "-c", "credential.helper=manager", "credential", "fill"],
        input=inp, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    token = ""
    for line in out.splitlines():
        if line.startswith("password="):
            token = line.split("=", 1)[1].strip()
    if not token:
        sys.exit("拿不到 GitHub 凭据，先在 Git Bash 里 push 一次让它记住密码。")
    return token


def api(method, path, token, payload=None, tries=4):
    url = API + path
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last = None
    for i in range(tries):
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", "Bearer " + token)
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("Content-Type", "application/json; charset=utf-8")
        req.add_header("User-Agent", "nlp-hw-uploader")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            last = f"HTTP {e.code}: {body[:300]}"
            if e.code in (401, 403, 404, 422):
                raise RuntimeError(f"{method} {path} -> {last}")
            # 5xx / 429 重试
        except Exception as e:  # 网络层错误
            last = repr(e)
        time.sleep(2 + 2 * i)
    raise RuntimeError(f"{method} {path} 重试 {tries} 次仍失败：{last}")


def git(*args):
    return subprocess.run(["git", "-C", ROOT] + list(args),
                          capture_output=True, text=True, encoding="utf-8").stdout


def git_ls_files():
    """用 -z 拿文件名，避免中文名被 core.quotepath 转义成 \\351\\231 这种。"""
    raw = subprocess.run(["git", "-C", ROOT, "ls-files", "-z"],
                         capture_output=True).stdout
    return [p.decode("utf-8") for p in raw.split(b"\0") if p]


def ensure_not_empty(token):
    """GitHub 的 blob API 在完全空的仓库上会返回 409 'Git Repository is empty'。
    先用 Contents API 放一个 README 把首次提交造出来，之后才能建 blob。"""
    try:
        api("GET", f"/repos/{OWNER}/{REPO}/git/ref/heads/main", token, tries=1)
        print("仓库已有 main 分支")
        return
    except RuntimeError:
        pass
    path = "README.md"
    with open(os.path.join(ROOT, path), "rb") as fh:
        content = base64.b64encode(fh.read()).decode("ascii")
    api("PUT", f"/repos/{OWNER}/{REPO}/contents/{path}", token, {
        "message": "init",
        "content": content,
        "branch": "main",
    })
    print("空仓库：已用 README.md 造出首次提交")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--message", default=None)
    ap.add_argument("--update", action="store_true",
                    help="在已有提交之上增量更新（带 parent，正常快进）")
    args = ap.parse_args()

    files = git_ls_files()
    if not files:
        sys.exit("git ls-files 是空的，先 git add。")
    print(f"待上传 {len(files)} 个文件")

    if args.dry_run:
        for f in files:
            print("  ", f)
        return

    token = get_token()
    me = api("GET", "/user", token)
    print("登录身份：", me["login"])

    head = None
    if args.update:
        head = api("GET", f"/repos/{OWNER}/{REPO}/commits/main", token)
    else:
        ensure_not_empty(token)

    entries = []
    for i, rel in enumerate(files, 1):
        ab = os.path.join(ROOT, rel.replace("/", os.sep))
        with open(ab, "rb") as fh:
            raw = fh.read()
        blob = api("POST", f"/repos/{OWNER}/{REPO}/git/blobs", token,
                   {"content": base64.b64encode(raw).decode("ascii"),
                    "encoding": "base64"})
        entries.append({"path": rel, "mode": "100644", "type": "blob",
                        "sha": blob["sha"]})
        print(f"  [{i}/{len(files)}] {rel}  {len(raw)} B  -> {blob['sha'][:8]}")

    tree_payload = {"tree": entries}
    if head:
        tree_payload["base_tree"] = head["commit"]["tree"]["sha"]
    tree = api("POST", f"/repos/{OWNER}/{REPO}/git/trees", token, tree_payload)
    print("tree:", tree["sha"])

    msg = args.message or git("log", "-1", "--format=%B").strip() or "initial commit"
    commit_payload = {
        "message": msg,
        "tree": tree["sha"],
        "author": {"name": "handsome686", "email": "cong_xin@foxmail.com"},
    }
    if head:
        commit_payload["parents"] = [head["sha"]]
    commit = api("POST", f"/repos/{OWNER}/{REPO}/git/commits", token, commit_payload)
    print("commit:", commit["sha"])

    # 空仓库没有 ref，先建；已存在就更新
    try:
        api("POST", f"/repos/{OWNER}/{REPO}/git/refs", token,
            {"ref": "refs/heads/main", "sha": commit["sha"]})
    except RuntimeError:
        api("PATCH", f"/repos/{OWNER}/{REPO}/git/refs/heads/main", token,
            {"sha": commit["sha"], "force": args.update is False})
    print("refs/heads/main 已指向", commit["sha"][:8])
    print(f"完成：https://github.com/{OWNER}/{REPO}")


if __name__ == "__main__":
    main()
