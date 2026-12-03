"""Format error AE: {"error": {"code": "...", "message": "..."}} (Kontrak API v1.2 bagian 5)."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("ae")


class AEError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


def body_error(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def _ringkas_validasi(exc: RequestValidationError) -> str:
    bagian = []
    for e in exc.errors()[:5]:
        lokasi = ".".join(str(x) for x in e.get("loc", []) if x != "body")
        bagian.append(f"{lokasi or 'body'}: {e.get('msg')}")
    return "; ".join(bagian)


def pasang_handler(app: FastAPI) -> None:
    @app.exception_handler(AEError)
    async def _ae(_: Request, exc: AEError):
        return JSONResponse(body_error(exc.code, exc.message), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _validasi(_: Request, exc: RequestValidationError):
        return JSONResponse(body_error("INVALID_INPUT", _ringkas_validasi(exc)), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        kode = {404: "ROUTE_NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return JSONResponse(body_error(kode, str(exc.detail)), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _lain(request: Request, exc: Exception):
        log.exception("Error tak terduga request_id=%s", request.headers.get("x-request-id"))
        return JSONResponse(body_error("INTERNAL_ERROR", "Terjadi kesalahan di layanan AI"), status_code=500)
