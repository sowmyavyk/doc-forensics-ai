import hashlib
import os
import shutil
import uuid
from pathlib import Path

import aiofiles
from fastapi import UploadFile

from src.common.core.config import get_config
from src.common.core.exceptions import ValidationError
from src.common.core.logging import get_logger

logger = get_logger(__name__)


class DocumentService:
    def __init__(self):
        self.config = get_config().document_service
        self._ensure_storage_dir()

    def _ensure_storage_dir(self) -> None:
        Path(self.config.storage_path).mkdir(parents=True, exist_ok=True)

    def _validate_file_format(self, filename: str) -> str:
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in self.config.allowed_formats:
            raise ValidationError(
                f"File format '{ext}' not allowed. Allowed: {self.config.allowed_formats}",
                field="file_format",
            )
        return ext

    def _validate_file_size(self, file_size: int) -> None:
        max_bytes = self.config.max_file_size_mb * 1024 * 1024
        if file_size > max_bytes:
            raise ValidationError(
                f"File size {file_size} exceeds maximum {max_bytes} bytes",
                field="file_size",
            )

    def _generate_document_id(self, content: bytes) -> str:
        hash_part = hashlib.sha256(content).hexdigest()[:12]
        return f"doc_{hash_part}_{uuid.uuid4().hex[:8]}"

    async def upload_document(self, file: UploadFile) -> tuple[str, str]:
        content = await file.read()
        self._validate_file_size(len(content))
        ext = self._validate_file_format(file.filename or "unknown")

        document_id = self._generate_document_id(content)
        filename = f"{document_id}.{ext}"
        filepath = Path(self.config.storage_path) / filename

        async with aiofiles.open(filepath, "wb") as f:
            await f.write(content)

        logger.info("document_uploaded", document_id=document_id, filename=filename)
        return document_id, str(filepath)

    def get_document_path(self, document_id: str) -> str | None:
        base_path = Path(self.config.storage_path)
        for ext in self.config.allowed_formats:
            path = base_path / f"{document_id}.{ext}"
            if path.exists():
                return str(path)
        return None

    def delete_document(self, document_id: str) -> bool:
        path = self.get_document_path(document_id)
        if path:
            os.remove(path)
            logger.info("document_deleted", document_id=document_id)
            return True
        return False

    def list_documents(self) -> list[str]:
        base_path = Path(self.config.storage_path)
        if not base_path.exists():
            return []
        return [f.stem for f in base_path.iterdir() if f.is_file()]
