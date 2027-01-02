# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""A WideSearch query, and a response with the extraction of its Markdown table."""

import re
from dataclasses import dataclass
from io import StringIO
from typing import Optional

import pandas as pd
from loguru import logger


@dataclass
class WideSearchQuery:
    instance_id: str
    query: str
    evaluation: dict
    answer: pd.DataFrame
    language: str


@dataclass
class WideSearchResponse:
    instance_id: str
    response: str
    messages: Optional[list[dict]] = None
    trial_idx: Optional[int] = None

    def extract_dataframe(self) -> pd.DataFrame | None:
        response_df = None
        markdown_str = re.findall(r"```markdown(.*?)```", self.response, re.DOTALL)
        if not markdown_str:
            pipe_positions = [m.start() for m in re.finditer(r"\|", self.response)]
            if len(pipe_positions) >= 4:
                first_pipe = pipe_positions[0]
                last_pipe = pipe_positions[-1]
                start = self.response.rfind("\n", 0, first_pipe)
                start = 0 if start == -1 else start
                end = self.response.find("\n", last_pipe)
                end = len(self.response) if end == -1 else end
                table_candidate = self.response[start:end]
                markdown_str = re.findall(r"((?:\|.*\n?)+)", table_candidate)
        if markdown_str:
            logger.debug(f"find markdown_str {markdown_str[0][:64]} ...")
            markdown_str = markdown_str[0].strip()
            lines = markdown_str.split("\n")
            lines[0] = lines[0].replace(" ", "").lower()  # columns
            lines = [line.strip() for line in lines]
            new_lines = []
            for line in lines:
                if set(line.strip()).issubset(set("|- :")) or "|" not in line:
                    continue
                new_lines.append("|".join([_line.strip() for _line in line.split("|")]))
            markdown_str = "\n".join(new_lines)
            response_df = pd.read_csv(StringIO(markdown_str), sep="|")
            response_df = response_df.loc[:, ~response_df.columns.str.startswith("Unnamed")]

        else:
            logger.error(f"response {self.response} not found markdown_str")
        return response_df
