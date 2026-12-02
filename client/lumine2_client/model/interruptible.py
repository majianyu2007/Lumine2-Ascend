"""Stop-aware wrapper around the model client: Ctrl+F12 abandons pending calls."""


class InterruptibleModel:
    def __init__(self, client, stop):
        self.client = client
        self.stop = stop
        self.was_reset = False

    def reset(self):
        if not self.was_reset:
            self.reset_context()

    def reset_context(self):
        """Explicit recovery must bypass the startup reset deduplication."""
        self.stop.call(self.client.reset)
        self.was_reset = True

    @property
    def mode(self):
        return self.client.mode

    @property
    def last_reasoning_context(self):
        return self.client.last_reasoning_context

    @property
    def last_request_timing(self):
        return getattr(self.client, "last_request_timing", None)

    def complete(self, messages, **kwargs):
        return self.stop.call(self.client.complete, messages, **kwargs)
