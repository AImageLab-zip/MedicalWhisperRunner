"""What a request may ask for."""
from . import config
from .errors import APIError


def find_model(name, param: str = "model") -> config.Model:
    if name not in config.MODEL_NAMES:
        raise APIError(404, f"The model '{name}' does not exist. Available: {', '.join(config.MODEL_NAMES)}.",
                       param=param, code="model_not_found")
    return config.MODEL_NAMES[name]


def check_language(model: config.Model, one, many=(), param: str = "language") -> str | None:
    """The code to give the model; None lets it tell. Several possible languages are left to it."""
    if one and many:
        raise APIError(400, "Send 'language' or 'languages', not both.", param="languages")
    codes = [one] if one else list(many)
    for code in codes:
        if not isinstance(code, str) or code.lower() not in model.languages:
            raise APIError(400, f"Language '{code}' is not supported. Supported: {', '.join(sorted(model.languages))}.",
                           param=param, code="unsupported_language")
    return codes[0].lower() if len(codes) == 1 else None
