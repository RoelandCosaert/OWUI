import asyncio
import json
import logging
import uuid
from typing import Optional

import aiohttp
import websockets
from pydantic import BaseModel

from open_webui.env import SRC_LOG_LEVELS

logger = logging.getLogger(__name__)
logger.setLevel(SRC_LOG_LEVELS["MAIN"])


class ResultModel(BaseModel):
    """
    Execute Code Result Model
    """

    stdout: Optional[str] = ""
    stderr: Optional[str] = ""
    result: Optional[str] = ""


# JWT and WEBUI_URL configuration for Jupyter container
# Credentials are stored in environment variables (per-kernel, safe for multi-user)

# Setup code that is prepended to user code when authentication is enabled
# This code:
# 1. Sets environment variables OWUI_JWT and OWUI_URL (per-kernel, no multi-user conflicts)
# 2. Provides helper functions that read from env vars
JUPYTER_AUTH_SETUP_CODE = '''
import os as _os

# OWUI Authentication Setup
# JWT and URL are available via:
# 1. Environment variables: OWUI_JWT, OWUI_URL
# 2. Helper functions: get_owui_auth(), upload_file_to_owui(), download_file_from_owui()

_os.environ["OWUI_JWT"] = """{jwt}"""
_os.environ["OWUI_URL"] = """{webui_url}"""

def get_owui_auth():
    """
    Returns a dict with 'jwt' and 'url' for authenticating with Open WebUI API.

    Usage:
        auth = get_owui_auth()
        headers = {{"Authorization": f"Bearer {{auth['jwt']}}"}}
        response = requests.post(f"{{auth['url']}}/api/v1/files/", headers=headers, files=files)
    """
    import os
    return {{"jwt": os.environ.get("OWUI_JWT", ""), "url": os.environ.get("OWUI_URL", "")}}

def upload_file_to_owui(file_path, filename=None):
    """
    Upload a file to Open WebUI and return the URL to access it.

    Args:
        file_path: Path to the file to upload
        filename: Optional filename override (defaults to basename of file_path)

    Returns:
        str: URL to access the uploaded file, or None if upload failed

    Usage:
        url = upload_file_to_owui("/tmp/output.csv", "results.csv")
        print(f"Download your file: {{url}}")
    """
    import requests
    from pathlib import Path

    auth = get_owui_auth()
    if not auth["jwt"] or not auth["url"]:
        print("Error: OWUI authentication not configured")
        return None

    file_path = Path(file_path)
    if not file_path.exists():
        print(f"Error: File not found: {{file_path}}")
        return None

    if filename is None:
        filename = file_path.name

    headers = {{"Authorization": f"Bearer {{auth['jwt']}}"}}

    try:
        with open(file_path, "rb") as f:
            files = {{"file": (filename, f)}}
            response = requests.post(
                f"{{auth['url']}}/api/v1/files/",
                headers=headers,
                files=files,
                params={{"process": "false"}}
            )

        if response.status_code == 200:
            data = response.json()
            file_id = data.get("id")
            if file_id:
                return f"{{auth['url']}}/api/v1/files/{{file_id}}/content"
        else:
            print(f"Error uploading file: {{response.status_code}} - {{response.text}}")
    except Exception as e:
        print(f"Error uploading file: {{e}}")

    return None

def download_file_from_owui(file_id, destination_path=None):
    """
    Download a file from Open WebUI by its ID.

    Args:
        file_id: The file ID (UUID) from Open WebUI
        destination_path: Optional path to save the file. If not provided,
                         saves to /tmp with the original filename.

    Returns:
        str: Path to the downloaded file, or None if download failed

    Usage:
        # Download a file that was passed to the LLM
        local_path = download_file_from_owui("abc123-def456-...")
        if local_path:
            df = pd.read_csv(local_path)
    """
    import requests
    from pathlib import Path

    auth = get_owui_auth()
    if not auth["jwt"] or not auth["url"]:
        print("Error: OWUI authentication not configured")
        return None

    headers = {{"Authorization": f"Bearer {{auth['jwt']}}"}}

    try:
        # Get file content
        response = requests.get(
            f"{{auth['url']}}/api/v1/files/{{file_id}}/content",
            headers=headers,
            stream=True
        )

        if response.status_code == 200:
            # Try to get filename from Content-Disposition header
            content_disposition = response.headers.get("Content-Disposition", "")
            filename = None
            if "filename=" in content_disposition:
                import re
                match = re.search(r'filename="?([^";\n]+)"?', content_disposition)
                if match:
                    filename = match.group(1)

            if not filename:
                filename = f"{{file_id}}"

            if destination_path is None:
                destination_path = Path("/tmp") / filename
            else:
                destination_path = Path(destination_path)

            # Ensure parent directory exists
            destination_path.parent.mkdir(parents=True, exist_ok=True)

            with open(destination_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            return str(destination_path)
        else:
            print(f"Error downloading file: {{response.status_code}} - {{response.text}}")
    except Exception as e:
        print(f"Error downloading file: {{e}}")

    return None

# Clean up namespace
del _os
'''


class JupyterCodeExecuter:
    """
    Execute code in jupyter notebook
    """

    def __init__(
        self,
        base_url: str,
        code: str,
        token: str = "",
        password: str = "",
        timeout: int = 60,
        user_token: str = "",
        webui_url: str = "",
    ):
        """
        :param base_url: Jupyter server URL (e.g., "http://localhost:8888")
        :param code: Code to execute
        :param token: Jupyter authentication token (optional)
        :param password: Jupyter password (optional)
        :param timeout: WebSocket timeout in seconds (default: 60s)
        :param user_token: Open WebUI JWT for the current user (optional)
        :param webui_url: Open WebUI base URL for API calls (optional)
        """
        self.base_url = base_url
        self.code = code
        self.token = token
        self.password = password
        self.timeout = timeout
        self.user_token = user_token
        self.webui_url = webui_url
        self.kernel_id = ""
        if self.base_url[-1] != "/":
            self.base_url += "/"
        self.session = aiohttp.ClientSession(trust_env=True, base_url=self.base_url)
        self.params = {}
        self.result = ResultModel()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.kernel_id:
            try:
                async with self.session.delete(
                    f"api/kernels/{self.kernel_id}", params=self.params
                ) as response:
                    response.raise_for_status()
            except Exception as err:
                logger.exception("close kernel failed, %s", err)
        await self.session.close()

    async def run(self) -> ResultModel:
        try:
            await self.sign_in()
            await self.init_kernel()

            # Prepend OWUI auth setup code if user_token and webui_url are provided
            if self.user_token and self.webui_url:
                auth_setup = JUPYTER_AUTH_SETUP_CODE.format(
                    jwt=self.user_token,
                    webui_url=self.webui_url,
                )
                self.code = auth_setup + "\n" + self.code

            await self.execute_code()
        except Exception as err:
            logger.exception("execute code failed, %s", err)
            self.result.stderr = f"Error: {err}"
        return self.result

    async def sign_in(self) -> None:
        # password authentication
        if self.password and not self.token:
            async with self.session.get("login") as response:
                response.raise_for_status()
                xsrf_token = response.cookies["_xsrf"].value
                if not xsrf_token:
                    raise ValueError("_xsrf token not found")
                self.session.cookie_jar.update_cookies(response.cookies)
                self.session.headers.update({"X-XSRFToken": xsrf_token})
            async with self.session.post(
                "login",
                data={"_xsrf": xsrf_token, "password": self.password},
                allow_redirects=False,
            ) as response:
                response.raise_for_status()
                self.session.cookie_jar.update_cookies(response.cookies)

        # token authentication
        if self.token:
            self.params.update({"token": self.token})

    async def init_kernel(self) -> None:
        async with self.session.post(url="api/kernels", params=self.params) as response:
            response.raise_for_status()
            kernel_data = await response.json()
            self.kernel_id = kernel_data["id"]

    def init_ws(self) -> (str, dict):
        ws_base = self.base_url.replace("http", "ws", 1)
        ws_params = "?" + "&".join([f"{key}={val}" for key, val in self.params.items()])
        websocket_url = f"{ws_base}api/kernels/{self.kernel_id}/channels{ws_params if len(ws_params) > 1 else ''}"
        ws_headers = {}
        if self.password and not self.token:
            ws_headers = {
                "Cookie": "; ".join(
                    [
                        f"{cookie.key}={cookie.value}"
                        for cookie in self.session.cookie_jar
                    ]
                ),
                **self.session.headers,
            }
        return websocket_url, ws_headers

    async def execute_code(self) -> None:
        # initialize ws
        websocket_url, ws_headers = self.init_ws()
        # execute
        async with websockets.connect(
            websocket_url, additional_headers=ws_headers
        ) as ws:
            await self.execute_in_jupyter(ws)

    async def execute_in_jupyter(self, ws) -> None:
        # send message
        msg_id = uuid.uuid4().hex
        await ws.send(
            json.dumps(
                {
                    "header": {
                        "msg_id": msg_id,
                        "msg_type": "execute_request",
                        "username": "user",
                        "session": uuid.uuid4().hex,
                        "date": "",
                        "version": "5.3",
                    },
                    "parent_header": {},
                    "metadata": {},
                    "content": {
                        "code": self.code,
                        "silent": False,
                        "store_history": True,
                        "user_expressions": {},
                        "allow_stdin": False,
                        "stop_on_error": True,
                    },
                    "channel": "shell",
                }
            )
        )
        # parse message
        stdout, stderr, result = "", "", []
        while True:
            try:
                # wait for message
                message = await asyncio.wait_for(ws.recv(), self.timeout)
                message_data = json.loads(message)
                # msg id not match, skip
                if message_data.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                # check message type
                msg_type = message_data.get("msg_type")
                match msg_type:
                    case "stream":
                        if message_data["content"]["name"] == "stdout":
                            stdout += message_data["content"]["text"]
                        elif message_data["content"]["name"] == "stderr":
                            stderr += message_data["content"]["text"]
                    case "execute_result" | "display_data":
                        data = message_data["content"]["data"]
                        if "image/png" in data:
                            result.append(f"data:image/png;base64,{data['image/png']}")
                        elif "text/plain" in data:
                            result.append(data["text/plain"])
                    case "error":
                        stderr += "\n".join(message_data["content"]["traceback"])
                    case "status":
                        if message_data["content"]["execution_state"] == "idle":
                            break

            except asyncio.TimeoutError:
                stderr += "\nExecution timed out."
                break
        self.result.stdout = stdout.strip()
        self.result.stderr = stderr.strip()
        self.result.result = "\n".join(result).strip() if result else ""


async def execute_code_jupyter(
    base_url: str,
    code: str,
    token: str = "",
    password: str = "",
    timeout: int = 60,
    user_token: str = "",
    webui_url: str = "",
) -> dict:
    """
    Execute Python code in a Jupyter notebook kernel.

    Args:
        base_url: Jupyter server URL (e.g., "http://localhost:8888")
        code: Python code to execute
        token: Jupyter authentication token (optional)
        password: Jupyter password (optional)
        timeout: WebSocket timeout in seconds (default: 60s)
        user_token: Open WebUI JWT for the current user (optional).
                   When provided along with webui_url, the JWT is made available
                   to the executed code via:
                   - Environment variables: OWUI_JWT, OWUI_URL
                   - Helper functions: get_owui_auth(), upload_file_to_owui(),
                     download_file_from_owui()
        webui_url: Open WebUI base URL for API calls (optional)

    Returns:
        dict with 'stdout', 'stderr', and 'result' keys
    """
    async with JupyterCodeExecuter(
        base_url, code, token, password, timeout, user_token, webui_url
    ) as executor:
        result = await executor.run()
        return result.model_dump()
