__all__ = ["AppException", "DocumentProcessingError", "ModelLoadError", "ValidationError"]


class AppException(Exception):
    def __init__(self, message: str, code: str = "INTERNAL_ERROR"):
        self.message = message
        self.code = code
        super().__init__(self.message)


class DocumentProcessingError(AppException):
    def __init__(self, message: str, document_id: Optional[str] = None):
        super().__init__(message, "DOCUMENT_PROCESSING_ERROR")
        self.document_id = document_id


class ModelLoadError(AppException):
    def __init__(self, message: str, model_name: Optional[str] = None):
        super().__init__(message, "MODEL_LOAD_ERROR")
        self.model_name = model_name


class ValidationError(AppException):
    def __init__(self, message: str, field: Optional[str] = None):
        super().__init__(message, "VALIDATION_ERROR")
        self.field = field


class ServiceUnavailableError(AppException):
    def __init__(self, message: str, service: Optional[str] = None):
        super().__init__(message, "SERVICE_UNAVAILABLE")
        self.service = service
