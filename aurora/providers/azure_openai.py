from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

try:
	from openai import AzureOpenAI
except Exception:  # pragma: no cover
	AzureOpenAI = None  # type: ignore


class AzureChatClient:
	"""Thin wrapper around Azure OpenAI Chat Completions API.

	Gracefully disables itself if environment variables are not present or SDK missing.
	"""

	def __init__(self, temperature: float = 0.0) -> None:
		self.endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
		self.api_key = os.getenv("AZURE_OPENAI_API_KEY")
		self.deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
		self.api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
		self.temperature = temperature
		self._enabled = bool(self.endpoint and self.api_key and self.deployment and AzureOpenAI is not None)
		self._client = None
		if self._enabled:
			self._client = AzureOpenAI(
				api_key=self.api_key,
				api_version=self.api_version,
				azure_endpoint=self.endpoint,
			)

	@property
	def enabled(self) -> bool:
		return self._enabled

	@retry(
		stop=stop_after_attempt(3),
		wait=wait_exponential(multiplier=1, min=1, max=8),
		retry=retry_if_exception_type(Exception),
	)
	def chat(self, messages: List[Dict[str, Any]], temperature: Optional[float] = None, response_format: Optional[str] = None) -> str:
		if not self.enabled or self._client is None:
			raise RuntimeError("AzureChatClient not enabled. Set Azure env vars and install openai.")
		model = self.deployment
		temp = self.temperature if temperature is None else temperature
		kwargs: Dict[str, Any] = {
			"model": model,
			"messages": messages,
			"temperature": temp,
		}
		if response_format == "json_object":
			kwargs["response_format"] = {"type": "json_object"}
		resp = self._client.chat.completions.create(**kwargs)
		content = resp.choices[0].message.content or ""
		return content

	def chat_json(self, messages: List[Dict[str, Any]], temperature: Optional[float] = None) -> Dict[str, Any]:
		text = self.chat(messages, temperature=temperature, response_format="json_object")
		try:
			return json.loads(text)
		except Exception:
			return {"raw": text}
