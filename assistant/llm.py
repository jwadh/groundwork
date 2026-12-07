"""One small wrapper so the rest of the code never cares which LLM provider you use.

Set these in a .env file (copy .env.example):
    LLM_PROVIDER = anthropic | openai | bedrock
    LLM_MODEL    = model name (optional; sensible default per provider)
plus that provider's key:
    ANTHROPIC_API_KEY   or   OPENAI_API_KEY   or   normal AWS credentials for Bedrock

If nothing is configured, available() returns False and later steps use offline fallbacks.
"""
from __future__ import annotations

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
    "bedrock": "anthropic.claude-sonnet-5-5",   # use the model ID enabled in your AWS account
}


class LLM:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "").lower().strip()
        self.model = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(self.provider)
        self._client = None
        self.error = None
        try:
            if self.provider == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
                import anthropic
                self._client = anthropic.Anthropic()
            elif self.provider == "openai" and os.getenv("OPENAI_API_KEY"):
                import openai
                self._client = openai.OpenAI()
            elif self.provider == "bedrock":
                import boto3
                self._client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
        except Exception as e:  # missing package, bad config, etc.
            self.error = f"{type(e).__name__}: {e}"
            self._client = None

    def available(self) -> bool:
        return self._client is not None

    def complete(self, system: str, user: str, max_tokens: int = 800, temperature: float = 0.0) -> str:
        """Send one prompt, get text back. temperature=0 keeps answers repeatable (good for evals)."""
        if not self.available():
            raise RuntimeError("No LLM configured. See .env.example.")
        if self.provider == "anthropic":
            args = dict(model=self.model, system=system, max_tokens=max_tokens,
                        messages=[{"role": "user", "content": user}])
            try:
                r = self._client.messages.create(**args, temperature=temperature)
            except TypeError:
                # Newer SDK versions don't accept temperature here, so call without it.
                r = self._client.messages.create(**args)
            text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            if not text.strip():
                # e.g. the model spent its whole budget thinking (stop_reason = max_tokens)
                return f"(No answer returned. stop_reason={r.stop_reason}. Try a higher max_tokens.)"
            return text
        if self.provider == "openai":
            r = self._client.chat.completions.create(model=self.model, temperature=temperature, max_tokens=max_tokens,
                                                     messages=[{"role": "system", "content": system},
                                                               {"role": "user", "content": user}])
            return r.choices[0].message.content
        if self.provider == "bedrock":   # Converse API works across Bedrock model families
            r = self._client.converse(modelId=self.model, system=[{"text": system}],
                                      messages=[{"role": "user", "content": [{"text": user}]}],
                                      inferenceConfig={"maxTokens": max_tokens, "temperature": temperature})
            return r["output"]["message"]["content"][0]["text"]
        raise RuntimeError(f"Unknown provider {self.provider}")

    def describe(self) -> str:
        if self.available():
            return f"{self.provider} / {self.model}"
        return f"not configured ({self.error or 'set LLM_PROVIDER and an API key in .env'})"