"""校验固定版本的 CNMBert 安全张量与词表，不执行仓库代码。"""
from pathlib import Path
import hashlib
from urllib.request import urlopen
from tempfile import TemporaryDirectory
import shutil

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT/"models"/"CNMBert"
REVISION = "7802eae9f8ae3a25a9f08aaddf46fb35fceb86ae"
FILES = {
"vocab.txt":"45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
"tokenizer_config.json":"61785aeaba176fba6d6489f27dccfd2ddee6aee2af0e590451cab7d8b57e0874",
"tokenizer.json":"53ff61207898738bbdc000f38abebef01041c8d23b6270c11855fc692d0a3ad6",
"config.json":"1926fdd16b9b68a58a0e35692a8d36dac1bb5785dbf248c4419169d359a918b1",
"README.md":"9ca1cbf8ca9353c21b10afc9a7e0e74ec8bf051c4932fd0bde3df284ceea0e35",
"model.safetensors":"89761d19c64e2d62705795e0b88b44b2c73cdba97408ef76b39fd3fd7b3a4ab2"}

def valid(path):
    if not path.exists():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()==FILES[path.name]

if __name__=="__main__":
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        dest=MODEL_DIR/name
        if not valid(dest):
            with TemporaryDirectory(dir=MODEL_DIR) as tmp:
                p=Path(tmp)/name
                with urlopen(f"https://huggingface.co/Midsummra/CNMBert/resolve/{REVISION}/{name}",timeout=90) as src,p.open("wb") as f:
                    shutil.copyfileobj(src,f)
                if not valid(p):
                    raise ValueError("文件校验不通过 "+name)
                p.replace(dest)
    print("CNMBERT 已校验")
