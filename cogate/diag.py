"""Per-round diagnostic records for the mechanism figures (--diag_jsonl).

Off by default. Each record is one JSON object per line, appended to $SEMI_DFL_DIAG_PATH
(default logs/<task>/diag.jsonl):
  kind='pl'        admission at an M/U-client: admitted count, pseudo-label accuracy, teachers, pi_i
  kind='eval'      per-class recall on the 512-image test batch
  kind='eval_full' per-class recall on the full test set
  kind='mix'       mixing error and contraction of the classifier mixing and of SemiDFL's mixing
"""
import json
import os

from config import diag_jsonl, task

_PATH = os.environ.get('SEMI_DFL_DIAG_PATH') or os.path.join('logs', str(task), 'diag.jsonl')


def diag_emit(**record):
    if not diag_jsonl:
        return
    try:
        folder = os.path.dirname(_PATH)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record) + '\n')
    except Exception:   # a diagnostic must never stop a run
        pass
