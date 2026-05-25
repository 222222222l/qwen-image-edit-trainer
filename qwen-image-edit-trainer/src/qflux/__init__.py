import os

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional bootstrap dependency
    load_dotenv = None

try:
    from huggingface_hub import login
except ImportError:  # pragma: no cover - optional bootstrap dependency
    login = None


package_dir = os.path.dirname(__file__)
package_dir = os.path.dirname(package_dir)
package_dir = os.path.dirname(package_dir)
env_path = os.path.join(package_dir, ".env")

if not os.environ.get("QFLUX_DOTENV_LOADED"):
    if os.path.exists(env_path):
        if load_dotenv is not None:
            load_dotenv(env_path)
            print("Environment variables loaded from .env file")
    os.environ["QFLUX_DOTENV_LOADED"] = "1"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token and login is not None:
        login(token=token)
        print("Logged in to Hugging Face")
