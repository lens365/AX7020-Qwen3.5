import os

RUNTIME_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(RUNTIME_DIR))
DATA_DIR = os.path.abspath(os.environ.get("QWEN_DATA_DIR", os.path.join(REPO_DIR, "artifacts")))
BITSTREAM_DIR = os.path.abspath(os.environ.get("QWEN_BITSTREAM_DIR", os.path.join(REPO_DIR, "bitstreams")))
