from pathlib import Path
import hashlib,shutil
from urllib.request import urlopen
URL='https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf'
SHA='74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'
def fetch():
    p=Path(__file__).resolve().parent/'models/qwen.gguf';p.parent.mkdir(exist_ok=True)
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==SHA:return
    with urlopen(URL,timeout=120) as r,p.with_suffix('.part').open('wb') as f:shutil.copyfileobj(r,f)
    assert hashlib.sha256(p.with_suffix('.part').read_bytes()).hexdigest()==SHA
    p.with_suffix('.part').replace(p)
if __name__=='__main__':fetch()
