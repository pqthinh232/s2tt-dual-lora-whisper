"""Vietnamese character-level CTC vocabulary built strictly from train.jsonl."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Iterable


class VietnameseCharCTCVocab:
    """
    Lightweight character-level CTC vocabulary for Vietnamese encoder supervision.
    - ID 0 is reserved for CTC `<blank>`.
    - ID 1 is `<unk>` for any unseen character at validation/test time.
    - Built strictly from `train.jsonl` `vi_norm` to prevent any data leakage.
    """

    BLANK_TOKEN = "<blank>"
    UNK_TOKEN = "<unk>"

    def __init__(self, id_to_char: list[str]) -> None:
        if len(id_to_char) < 2 or id_to_char[0] != self.BLANK_TOKEN:
            raise ValueError("Index 0 must be <blank>.")
        self.id_to_char = list(id_to_char)
        self.char_to_id = {ch: idx for idx, ch in enumerate(self.id_to_char)}

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return self.char_to_id.get(self.UNK_TOKEN, 1)

    def __len__(self) -> int:
        return len(self.id_to_char)

    @classmethod
    def build_from_texts(cls, train_texts: Iterable[str]) -> "VietnameseCharCTCVocab":
        chars: set[str] = set()
        for txt in train_texts:
            norm = unicodedata.normalize("NFC", txt.strip().lower())
            for ch in norm:
                chars.add(ch)
        ordered = [cls.BLANK_TOKEN, cls.UNK_TOKEN] + sorted(chars)
        return cls(ordered)

    @classmethod
    def build_from_train_manifest(cls, train_manifest_path: Path) -> "VietnameseCharCTCVocab":
        texts: list[str] = []
        with Path(train_manifest_path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                texts.append(str(row.get("vi_norm") or row.get("vi_raw") or ""))
        return cls.build_from_texts(texts)

    def encode(self, text: str) -> list[int]:
        norm = unicodedata.normalize("NFC", text.strip().lower())
        ids = [self.char_to_id.get(ch, self.unk_id) for ch in norm]
        # Avoid zero-length CTC targets
        return ids if ids else [self.unk_id]

    def decode_greedy(self, token_ids: Iterable[int]) -> str:
        out: list[str] = []
        prev = -1
        for tid in token_ids:
            if tid != prev and tid != self.blank_id and 0 <= tid < len(self.id_to_char):
                tok = self.id_to_char[tid]
                if tok != self.UNK_TOKEN:
                    out.append(tok)
            prev = tid
        return "".join(out)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"id_to_char": self.id_to_char}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "VietnameseCharCTCVocab":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(obj["id_to_char"])
