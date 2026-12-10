#!/usr/bin/env python3
"""Overwrite an existing Google Doc (or Drive file) in-place, preserving its File ID."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_DOCS_MAX_UTF16_CHARS = 1_024_000
SCOPES = [
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/documents",
]

_URL_ID_PATTERNS = (
    re.compile(r"/d/([a-zA-Z0-9_-]{10,})"),
    re.compile(r"[?&]id=([a-zA-Z0-9_-]{10,})"),
)
_BARE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{10,}$")


def utf16_len(text: str) -> int:
    """Return length in UTF-16 code units, matching Google Docs API indexing."""
    return len(text.encode("utf-16-le")) // 2


def extract_file_id(raw_value: str) -> str:
    """Extract a Google Drive/Docs file ID from either a bare ID or a share URL."""
    value = raw_value.strip()
    if not value:
        raise ValueError("GDRIVE_FILE_ID is empty.")

    for pattern in _URL_ID_PATTERNS:
        match = pattern.search(value)
        if match:
            return match.group(1)

    if _BARE_ID_PATTERN.match(value):
        return value

    raise ValueError(
        "Invalid GDRIVE_FILE_ID format. Provide a Google Doc/Drive file ID or URL "
        "containing `/d/<FILE_ID>`."
    )


def parse_service_account_json(raw_text: str) -> dict[str, Any]:
    """Parse service account credentials from raw JSON or base64-encoded JSON."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Service account credential content is empty.")

    if not text.startswith("{"):
        compact = "".join(text.split())
        try:
            decoded = base64.b64decode(compact, validate=True)
            text = decoded.decode("utf-8")
        except (binascii.Error, UnicodeDecodeError) as exc:
            raise ValueError(
                "GCP_SA_KEY is neither valid JSON nor valid base64-encoded UTF-8 JSON."
            ) from exc

    try:
        info = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"GCP_SA_KEY is not valid JSON: {exc}") from exc

    if not isinstance(info, dict):
        raise ValueError("GCP_SA_KEY JSON root must be an object.")

    cred_type = info.get("type")
    if cred_type != "service_account":
        raise ValueError(
            f"Expected a Google Cloud Service Account JSON (`type: service_account`), "
            f"got `type: {cred_type!r}`. Do not use an OAuth Desktop/Web client JSON."
        )

    for required_field in ("client_email", "private_key"):
        if not info.get(required_field):
            raise ValueError(
                f"Service account JSON is missing required field `{required_field}`."
            )

    return info


def load_service_account_info(credentials_file: Path | None) -> dict[str, Any]:
    """Load service account JSON from explicit path or environment variables."""
    if credentials_file is not None:
        if not credentials_file.is_file():
            raise FileNotFoundError(f"Credentials file not found: {credentials_file}")
        return parse_service_account_json(credentials_file.read_text(encoding="utf-8"))

    env_json = os.environ.get("GCP_SA_KEY")
    if env_json:
        return parse_service_account_json(env_json)

    env_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if env_path:
        path = Path(env_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"GOOGLE_APPLICATION_CREDENTIALS points to missing file: {path}"
            )
        return parse_service_account_json(path.read_text(encoding="utf-8"))

    raise ValueError(
        "No credentials provided. Set GCP_SA_KEY (or pass --credentials-file)."
    )


def split_text_chunks(text: str, max_chars: int = 50_000) -> list[str]:
    """Split text into chunks up to max_chars, preferring newline boundaries."""
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    total = len(text)
    while start < total:
        end = min(start + max_chars, total)
        if end < total:
            newline_pos = text.rfind("\n", start, end)
            if newline_pos > start:
                end = newline_pos + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def extract_http_error_details(err: Exception) -> tuple[int | None, str, str]:
    """Extract (status_code, reason, message) from googleapiclient HttpError."""
    status = getattr(getattr(err, "resp", None), "status", None)
    reason = ""
    message = str(err)
    content = getattr(err, "content", None)
    if content:
        try:
            payload = json.loads(content.decode("utf-8", errors="replace"))
            err_obj = payload.get("error", {})
            message = err_obj.get("message", message)
            errors = err_obj.get("errors") or []
            if errors and isinstance(errors, list):
                reason = errors[0].get("reason", "")
        except Exception:
            pass
    return status, reason, message


def is_api_disabled_error(status: int | None, reason: str, message: str) -> bool:
    """Return True when GCP reports that an API is not enabled in the project."""
    if reason in {"accessNotConfigured", "SERVICE_DISABLED"}:
        return True
    lowered = message.lower()
    return status == 403 and (
        "has not been used in project" in lowered or "is disabled" in lowered
    )


def update_via_docs_api(docs_service: Any, file_id: str, content: str) -> dict[str, Any]:
    """Replace the entire body of an existing Google Doc using Google Docs API."""
    doc = docs_service.documents().get(documentId=file_id).execute()
    body_content = doc.get("body", {}).get("content", [])
    end_index = body_content[-1].get("endIndex", 1) if body_content else 1

    requests: list[dict[str, Any]] = []
    if end_index > 2:
        requests.append(
            {
                "deleteContentRange": {
                    "range": {
                        "startIndex": 1,
                        "endIndex": end_index - 1,
                    }
                }
            }
        )

    # Insert chunks in reverse order at index 1 so no UTF-16 offset tracking is needed.
    chunks = split_text_chunks(content)
    for chunk in reversed(chunks):
        requests.append(
            {
                "insertText": {
                    "location": {"index": 1},
                    "text": chunk,
                }
            }
        )

    docs_service.documents().batchUpdate(
        documentId=file_id,
        body={"requests": requests},
    ).execute()

    return {
        "documentId": doc.get("documentId", file_id),
        "title": doc.get("title", ""),
        "chunks": len(chunks),
        "previousEndIndex": end_index,
    }


def update_via_drive_api(
    drive_service: Any,
    file_id: str,
    input_path: Path,
    target_is_gdoc: bool,
    upload_mime: str = "text/markdown",
) -> dict[str, Any]:
    """Overwrite file content in-place using Google Drive API files.update."""
    from googleapiclient.http import MediaFileUpload

    body: dict[str, Any] = {"mimeType": GOOGLE_DOC_MIME} if target_is_gdoc else {}
    media = MediaFileUpload(str(input_path), mimetype=upload_mime, resumable=True)
    return (
        drive_service.files()
        .update(
            fileId=file_id,
            body=body,
            media_body=media,
            supportsAllDrives=True,
            fields="id,name,mimeType,modifiedTime,webViewLink",
        )
        .execute()
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync bundled codebase Markdown into an existing Google Doc (same File ID)."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Path to the bundled Markdown/text file.",
    )
    parser.add_argument(
        "--file-id",
        default=None,
        help="Target Google Doc/Drive file ID or URL (defaults to GDRIVE_FILE_ID env var).",
    )
    parser.add_argument(
        "--credentials-file",
        type=Path,
        default=None,
        help="Path to Service Account JSON file (defaults to GCP_SA_KEY env var).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "docs-api", "drive-api"),
        default="auto",
        help="Update backend for native Google Docs (default: auto).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, file ID, and credentials without calling Google APIs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.input.is_file():
        print(f"Error: input bundle file not found: {args.input}", file=sys.stderr)
        return 1

    content = (
        args.input.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    char_count = utf16_len(content)
    if char_count > GOOGLE_DOCS_MAX_UTF16_CHARS:
        print(
            f"Error: bundle has {char_count:,} UTF-16 chars, exceeding Google Docs' "
            f"{GOOGLE_DOCS_MAX_UTF16_CHARS:,}-char limit.",
            file=sys.stderr,
        )
        return 1

    raw_file_id = args.file_id or os.environ.get("GDRIVE_FILE_ID", "")
    try:
        file_id = extract_file_id(raw_file_id)
        sa_info = load_service_account_info(args.credentials_file)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    client_email = sa_info["client_email"]
    print(
        f"Prepared upload: file_id={file_id} | service_account={client_email} | "
        f"chars={char_count:,} | mode={args.mode}"
    )

    if args.dry_run:
        print("Dry-run checks passed.")
        return 0

    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError

    creds = service_account.Credentials.from_service_account_info(sa_info, scopes=SCOPES)
    drive_service = build("drive", "v3", credentials=creds, cache_discovery=False)
    docs_service = build("docs", "v1", credentials=creds, cache_discovery=False)

    file_meta: dict[str, Any] | None = None
    drive_api_disabled = False
    try:
        file_meta = (
            drive_service.files()
            .get(
                fileId=file_id,
                fields="id,name,mimeType,capabilities(canEdit),webViewLink",
                supportsAllDrives=True,
            )
            .execute()
        )
    except HttpError as err:
        status, reason, message = extract_http_error_details(err)
        if status == 404:
            print(
                f"Error (404): Target file `{file_id}` not found or not accessible.\n"
                f"Please share the Google Doc with `{client_email}` as Editor (编辑者).",
                file=sys.stderr,
            )
            return 1
        if is_api_disabled_error(status, reason, message):
            drive_api_disabled = True
            print(
                "Warning: Google Drive API is not enabled in this GCP project; "
                "attempting Google Docs API directly.",
                file=sys.stderr,
            )
        else:
            print(f"Drive metadata check failed ({status}, {reason}): {message}", file=sys.stderr)
            return 1

    if file_meta is not None:
        can_edit = file_meta.get("capabilities", {}).get("canEdit", True)
        mime_type = file_meta.get("mimeType", "")
        name = file_meta.get("name", "")
        print(f"Target file: name={name!r} | mimeType={mime_type} | canEdit={can_edit}")
        if not can_edit:
            print(
                f"Error: Service account `{client_email}` does not have edit permission on `{file_id}`.\n"
                "Please change its sharing role on the Google Doc from Viewer/Commenter to Editor (编辑者).",
                file=sys.stderr,
            )
            return 1
    else:
        mime_type = GOOGLE_DOC_MIME

    # Non-Google-Doc Drive files (e.g. raw .md/.txt) must be updated via Drive API.
    if mime_type != GOOGLE_DOC_MIME:
        print(
            "Note: Target file is not a native Google Doc (`application/vnd.google-apps.document`). "
            "Updating via Drive API directly. Note that NotebookLM Google Drive picker normally "
            "requires a native Google Doc for sync."
        )
        try:
            updated = update_via_drive_api(drive_service, file_id, args.input, target_is_gdoc=False)
            print(
                f"Updated Drive file in-place: id={updated.get('id')} | "
                f"modifiedTime={updated.get('modifiedTime')}"
            )
            return 0
        except HttpError as err:
            status, reason, message = extract_http_error_details(err)
            print(f"Drive update failed ({status}, {reason}): {message}", file=sys.stderr)
            return 1

    # Native Google Doc: prefer Docs API (verbatim lossless text) unless drive-api is requested.
    if args.mode in ("auto", "docs-api"):
        try:
            res = update_via_docs_api(docs_service, file_id, content)
            print(
                f"Updated Google Doc via Docs API: id={res['documentId']} | "
                f"title={res['title']!r} | chunks={res['chunks']}"
            )
            if file_meta and file_meta.get("webViewLink"):
                print(f"Document URL: {file_meta['webViewLink']}")
            return 0
        except HttpError as err:
            status, reason, message = extract_http_error_details(err)
            if args.mode == "docs-api" or drive_api_disabled:
                if is_api_disabled_error(status, reason, message):
                    print(
                        "Error: Google Docs API (`docs.googleapis.com`) is not enabled in your GCP project.\n"
                        f"Details: {message}",
                        file=sys.stderr,
                    )
                else:
                    print(f"Docs API update failed ({status}, {reason}): {message}", file=sys.stderr)
                return 1
            print(
                f"Docs API unavailable ({status}, {reason}): {message}\n"
                "Falling back to Drive API files.update...",
                file=sys.stderr,
            )

    # Fallback or explicit --mode drive-api: attempt Drive API conversion update.
    for upload_mime in ("text/markdown", "text/plain"):
        try:
            updated = update_via_drive_api(
                drive_service,
                file_id,
                args.input,
                target_is_gdoc=True,
                upload_mime=upload_mime,
            )
            if updated.get("mimeType") != GOOGLE_DOC_MIME:
                print(
                    f"Warning: target mimeType changed unexpectedly to {updated.get('mimeType')!r}",
                    file=sys.stderr,
                )
            print(
                f"Updated Google Doc via Drive API ({upload_mime}): id={updated.get('id')} | "
                f"modifiedTime={updated.get('modifiedTime')}"
            )
            return 0
        except HttpError as err:
            status, reason, message = extract_http_error_details(err)
            print(
                f"Drive API update with `{upload_mime}` failed ({status}, {reason}): {message}",
                file=sys.stderr,
            )

    print(
        "Error: Could not overwrite native Google Doc via Drive API alone.\n"
        "Please enable `Google Docs API` (docs.googleapis.com) in Google Cloud Console "
        "for this Service Account's project and re-run the workflow.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
