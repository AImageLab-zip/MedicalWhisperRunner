"""Errors in OpenAI's format, so that its clients raise the exceptions their users expect."""
from fastapi.responses import JSONResponse


class APIError(Exception):
    def __init__(self, status: int, message: str, *, type: str = "invalid_request_error",
                 param: str | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status, self.message, self.type, self.param, self.code = status, message, type, param, code

    def body(self) -> dict:
        return {"message": self.message, "type": self.type, "param": self.param, "code": self.code}

    def response(self) -> JSONResponse:
        headers = {"Retry-After": "10"} if self.status in (429, 503) else None
        return JSONResponse({"error": self.body()}, self.status, headers)


def unavailable(message: str = "The transcription workers are not available right now. Try again shortly.") -> APIError:
    return APIError(503, message, type="server_error", code="service_unavailable")
