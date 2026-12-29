# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import json
import re
from typing import Optional


def norm_column(col: str) -> str:
    return col.strip().lower().replace(" ", "")


def parse_markdown_json(completion: str) -> Optional[dict]:
    pat = r"```json\s*(\{.*?\})\s*```"
    matches = re.findall(pat, completion, re.DOTALL)
    if not matches:
        return None
    json_str = matches[-1]
    try:
        json_obj = json.loads(json_str)
    except Exception:
        return None
    return json_obj
