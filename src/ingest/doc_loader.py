import hashlib
import os
import re
from datetime import datetime, timezone


class DocumentLoader:

    def load(self, path: str) -> dict:
        if path.startswith("http://") or path.startswith("https://"):
            return self._load_url(path)

        ext = os.path.splitext(path)[1].lower()
        if ext == ".pdf":
            raw_text = self._load_pdf(path)
        elif ext in (".html", ".htm"):
            raw_text = self._load_html(path)
        elif ext in (".txt", ".md"):
            raw_text = self._load_text(path)
        else:
            raise ValueError(f"Unsupported format: {ext}. Supported: .pdf, .html, .htm, .txt, .md or http(s) URL")

        raw_text = self._normalize_whitespace(raw_text)
        doc_id = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]

        result = {
            "doc_id": doc_id,
            "filename": os.path.basename(path),
            "raw_text": raw_text,
            "format": ext.lstrip(".") or "url",
            "loaded_at": datetime.now(timezone.utc).isoformat(),
            "char_count": len(raw_text),
        }
        print(f"Loaded {result['filename']}: {result['char_count']} chars")
        return result

    def _load_pdf(self, path: str) -> str:
        from pdfminer.high_level import extract_text
        return extract_text(path) or ""

    def _load_html(self, path: str) -> str:
        from bs4 import BeautifulSoup
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        return self._extract_soup_text(soup)

    def _load_url(self, url: str) -> str:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        raw_text = self._extract_soup_text(soup)
        raw_text = self._normalize_whitespace(raw_text)
        doc_id = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]
        return {
            "doc_id": doc_id,
            "filename": url.split("/")[-1] or "webpage",
            "raw_text": raw_text,
            "format": "url",
            "loaded_at": datetime.now(timezone.utc).isoformat(),
            "char_count": len(raw_text),
        }

    def _extract_soup_text(self, soup) -> str:
        for tag in soup(["nav", "footer", "script", "style", "header"]):
            tag.decompose()
        parts = []
        for tag in soup.find_all(["p", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
            text = tag.get_text(separator=" ", strip=True)
            if text:
                parts.append(text)
        return "\n".join(parts)

    def _load_text(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    def _normalize_whitespace(self, text: str) -> str:
        # Normalize multiple newlines to max 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Normalize multiple spaces
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()
