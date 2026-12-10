# MiniLLM 自动同步到 Google 文档（NotebookLM / Gemini Notebook）配置指南

每次向 `main` 分支 `push` 代码（或在 GitHub Actions 页面手动触发 `workflow_dispatch`）时，[sync-to-gdrive.yml](workflows/sync-to-gdrive.yml) 会自动执行以下两步：

1. 运行 [bundle_repo.py](scripts/bundle_repo.py)，将仓库中已跟踪的源码、头文件、构建配置与文档（`.h`、`.cpp`、`.cu`、`.py`、`CMakeLists.txt`、`README.md`、`docs/*.md` 等）连同目录树打包成一个 Markdown 快照。
2. 运行 [sync_to_gdocs.py](scripts/sync_to_gdocs.py)，通过 Google Cloud 服务账号将最新快照覆盖写入 Google 云端硬盘里的同一个原生 Google 文档（保持 File ID 不变）。

---

## 第一步：在 Google Cloud 准备服务账号

1. 打开 [Google Cloud Console](https://console.cloud.google.com/)，新建或选择一个项目。
2. 在 **API 和服务 → 库（APIs & Services → Library）** 中同时启用以下两个 API（均免费）：
   - **Google Drive API**（`drive.googleapis.com`）
   - **Google Docs API**（`docs.googleapis.com`，用于无损覆盖写入原生 Google 文档且保持 ID 不变）
3. 进入 **IAM 与管理 → 服务账号（Service Accounts）**：
   - 点击 **创建服务账号**，名称随意（例如 `minillm-notebook-sync`），无需授予额外 GCP 项目角色即可完成创建。
   - 点进该服务账号，切到 **密钥（Keys）→ 添加密钥 → 创建新密钥 → JSON**，下载并妥善保存这个 `.json` 文件（内含 `client_email` 与 `private_key`）。

---

## 第二步：在 Google 云端硬盘创建目标 Google 文档

> **重要**：必须创建**原生 Google 文档**（Google Docs，MIME 类型为 `application/vnd.google-apps.document`），不要直接上传 `.md` 或 `.txt` 文件——NotebookLM 从 Google 云端硬盘导入来源时仅支持原生 Google 文档进行同步。

1. 打开 [Google Drive](https://drive.google.com/)，点击 **新建 → Google 文档（空白文档）**，可命名为 `MiniLLM Codebase`（脚本会保留你设置的文档标题）。
2. 点击右上角 **共享（Share）**：
   - 填入第一步服务账号 JSON 中的 `client_email`（形如 `xxx@your-project.iam.gserviceaccount.com`）。
   - 权限务必选择 **编辑者（Editor）**（取消勾选“通知用户”即可，因为服务账号没有收件箱）。
   - **为什么不用服务账号自己新建文件？** Google Cloud 服务账号在个人场景下自身 Drive 配额为 0 GB；由你的个人账号创建文档并共享给服务账号编辑，文件归属于你的个人云端硬盘，既不会报配额不足，File ID 也始终不变。
3. 复制该文档的 URL（如 `https://docs.google.com/document/d/<FILE_ID>/edit`）或其中的 `<FILE_ID>`。

---

## 第三步：配置 GitHub Actions Secrets

打开 GitHub 仓库页面：**Settings → Secrets and variables → Actions → New repository secret**，新增以下两个 Secret：

| Secret 名称 | 填入内容 |
| --- | --- |
| `GCP_SA_KEY` | 第一步下载的服务账号 JSON 文件的**完整文本内容**（也支持 Base64 编码后的单行字符串） |
| `GDRIVE_FILE_ID` | 第二步 Google 文档的 **File ID** 或**完整 URL**（脚本会自动提取 `/d/<ID>`） |

---

## 第四步：测试运行与接入 Gemini Notebook（NotebookLM）

1. 在 GitHub 仓库的 **Actions** 标签页中选择 **Sync Codebase to Google Docs**，点击 **Run workflow** 手动触发一次，确认日志输出 `Updated Google Doc via Docs API`。
2. 打开 [NotebookLM](https://notebooklm.google.com/)（Gemini Notebook），在你的笔记本中点击 **添加来源 → Google 云端硬盘 → Google 文档**，选择刚刚的 `MiniLLM Codebase`。
3. 之后每次向 `main` 分支 `push` 代码，GitHub Actions 都会自动刷新同一份 Google 文档。NotebookLM 支持自动同步 Google 文档变更；如果刚推完代码想立刻生效，也可在 NotebookLM 来源面板点击 **“点击与 Google 云端硬盘同步（Click to sync with Google Drive）”** 立即拉取最新版。

---

## 本地调试（可选）

仅本地预览合并结果（不上传）：

```bash
python .github/scripts/bundle_repo.py -o build/minillm_codebase.md
```

如果本地同时包含尚未 `git add` 的新文件，可加 `--include-untracked`：

```bash
python .github/scripts/bundle_repo.py --include-untracked -o build/minillm_codebase.md
```
