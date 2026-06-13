import os
from core.chatbot_utils import ChatbotBase
from core.chatbot_utils import LocalPortSaverTransport

from openai import OpenAI
import httpx
from dotenv import load_dotenv

class LocalLlama(ChatbotBase):
    """
        Local Llama 3.1 8B served by Ollama (or any OpenAI-compatible server),
        reached through a TLS reverse proxy so the capture pipeline still sees
        encrypted TLS records. Configure via .env:
            LOCAL_LLM_BASE_URL   (default https://localhost:8443/v1)
            LOCAL_LLM_MODEL      (default llama3.1:8b)
            LOCAL_LLM_SNI        (default localhost) - hostname the proxy cert uses
    """

    def __init__(self, remote_tls_port=443):
        """
            Creates an instance.
        """

        # Call superclass
        super().__init__(remote_tls_port)

        # Load environment variables from .env file
        load_dotenv()

        # Local server settings (sensible defaults for an Ollama + TLS-proxy setup)
        self._base_url = os.getenv('LOCAL_LLM_BASE_URL', 'https://localhost:8443/v1')
        self._model = os.getenv('LOCAL_LLM_MODEL', 'llama3.1:8b')
        self._sni = os.getenv('LOCAL_LLM_SNI', 'localhost')

        # Create client that also saves the local port. verify=False because the
        # local TLS proxy uses a self-signed certificate (fine for local research).
        self._transport = LocalPortSaverTransport(verify=False)
        self._client = OpenAI(
            base_url=self._base_url,
            api_key=os.getenv('LOCAL_LLM_API_KEY', 'ollama'),  # Ollama ignores the key
            http_client=httpx.Client(transport=self._transport)
        )

    def send_prompt(self, prompt, temperature):
        """
            Sends a prompt. Pulls data back as fast as possible (asynchronously) but waits.
            Returns a tuple of (response, local_port) - if local port cannot be determined return (response, None).
        """

        # Send prompt
        response = []
        stream = self._client.chat.completions.create(
            extra_body={},
            model=self._model,
            messages=[ { 'role': 'user', 'content': prompt } ],
            stream=True,
            temperature=temperature
        )
        for chunk in stream:
            if len(chunk.choices) > 0 and chunk.choices[0].delta.content:
                response.append(chunk.choices[0].delta.content)

        # Return response
        return (response, self._transport.get_local_port())

    def get_temperature(self):
        """
            Gets the temperature of the model.
        """

        # For now we just return the default of 1.0
        return 1.0

    def get_common_name(self):
        """
            Gets the common name of the model.
        """

        # Return common name
        return f'{self._model} (local)'

    def match_tls_server_name(self, server_name):
        """
            Matches the TLS server name.
        """

        # Match the SNI presented to the local TLS proxy
        return self._sni in server_name
