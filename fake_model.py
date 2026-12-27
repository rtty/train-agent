class FakeModel:
    """Return recorded model replies in order and keep a log of prompts."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[str] = []

    def complete(self, text: str) -> str:
        self.calls.append(text)
        if not self._responses:
            raise RuntimeError("Модель вызвана больше раз, чем предусмотрено сценарием")
        return self._responses.pop(0)
