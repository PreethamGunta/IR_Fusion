from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]

snapshot_download(repo_id='nonameplease/M3FD_Detecion', repo_type='dataset',
                  local_dir=str(ROOT / 'data' / 'm3fd' / 'M3FD'))
