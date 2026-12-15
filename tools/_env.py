"""Settings for the phone / labeling tools: .env at the repo root (see .env.example), else the environment."""
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_f = os.path.join(REPO, ".env")
if os.path.exists(_f):
    for _line in open(_f, encoding="utf-8"):
        if "=" in _line and not _line.lstrip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))


def get(key, default=""):
    return os.environ.get(key) or default


APP_ID = get("APP_ID", "org.atypicalspeech.voice")                     # the Android app's id
DATA_ROOT = os.path.abspath(get("DATA_ROOT", os.path.join(REPO, "..", "recordings")))  # whatsapp_N/, phone_1/, not_her/
LABELING_APP = os.path.abspath(get("LABELING_APP", os.path.join(REPO, "..", "speech-labeling-app")))
LABELING_CONFIG = get("LABELING_CONFIG", "config.json")               # file name inside LABELING_APP
SHERPA_MODEL = get("SHERPA_MODEL")                                     # folder with encoder/decoder/joiner .onnx
WSL_PYTHON = get("WSL_PYTHON")                                          # run sherpa-onnx in WSL with this python
CONF_REFERENCE = get("CONF_REFERENCE")                                  # CSV whose confidences set the scale
WA_KEY_FILE = get("WA_KEY_FILE")                                        # 64-digit WhatsApp backup key
WADECRYPT = get("WADECRYPT", "wadecrypt")                               # from wa-crypt-tools
WA_CONTACTS = get("WA_CONTACTS")                                        # CSV phone,name (optional)
WA_VCF = get("WA_VCF")                                                  # contacts export .vcf (optional)
SERVER_HOST = get("SERVER_HOST", "server")                              # ssh alias
SERVER_DIR = get("SERVER_DIR", "/root/speech-labeling")
SERVER_CONTAINER = get("SERVER_CONTAINER", "speech-labeler")
SERVER_DOCKER_ARGS = get("SERVER_DOCKER_ARGS")                          # e.g. --network proxy-net


def labels_db_name():
    """File name of the labeling DB, from the labeling app's config (labels_path)."""
    import json
    try:
        cfg = json.load(open(os.path.join(LABELING_APP, LABELING_CONFIG), encoding="utf-8"))
        return os.path.basename(cfg.get("labels_path", "labels.db"))
    except OSError:
        return "labels.db"
