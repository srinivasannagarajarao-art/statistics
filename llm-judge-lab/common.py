"""
common.py - shared plumbing for the LLM Judge Lab notebooks.

Kept deliberately small. Everything you are meant to *learn* (rubrics, prompts,
metrics, validators, simulations) lives inside the notebooks themselves. This
file only holds:

  1. Data loading (HelpSteer2 from Hugging Face, cached locally, with an
     offline synthetic fallback so the notebooks always run).
  2. LLM clients with one interface:
        - MockJudgeClient : a *simulated* LLM judge. No API key, no cost.
                            Lets you learn the whole workflow first.
        - BedrockClient   : a real judge on Amazon Bedrock (Converse API).
  3. Small helpers: paths, item ids, cost table, the gold-label rule.

Switch every notebook from mock to real by changing one line:
    client = get_client("bedrock", model_id="<your Bedrock model id>")
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import random
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

HS2_BASE = "https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/main"
HS2_FILES = {
    "validation": "validation.jsonl.gz",          # ~1k rows, ~0.6 MB
    "train": "train.jsonl.gz",                    # ~20k rows, ~11 MB
    "disagreements": "disagreements/disagreements.jsonl.gz",  # per-annotator scores, ~13 MB
}
ATTRIBUTES = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def item_id(prompt: str, response: str) -> str:
    """Stable id for a prompt-response pair (same text -> same id)."""
    return hashlib.sha1((prompt + "\x1f" + response).encode("utf-8")).hexdigest()[:12]


def _download(split: str) -> Optional[Path]:
    """Download a HelpSteer2 file once and cache it in ./data. Returns None if offline."""
    fname = HS2_FILES[split]
    local = DATA_DIR / f"helpsteer2_{split}.jsonl.gz"
    if local.exists() and local.stat().st_size > 1000:
        return local
    url = f"{HS2_BASE}/{fname}"
    try:
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, local)
        return local
    except Exception as e:  # offline, proxy, etc.
        print(f"  could not download ({e.__class__.__name__}: {e}).")
        if local.exists():
            local.unlink()
        return None


def load_helpsteer2(split: str = "validation", n: Optional[int] = None, seed: int = 42) -> pd.DataFrame:
    """
    Load HelpSteer2 (prompt, response, 5 human scores 0-4).
    Falls back to a synthetic dataset with the same columns if the download fails,
    so every notebook still runs. A `source` column tells you which one you got.
    """
    path = _download(split)
    if path is not None:
        df = pd.read_json(path, lines=True, compression="gzip")
        df["source"] = "helpsteer2"
    else:
        print("  -> using SYNTHETIC fallback data (numbers will differ from the real dataset).")
        df = synthetic_items(1200 if n is None else max(n, 200), seed=seed)
    df.insert(0, "item_id", [item_id(p, r) for p, r in zip(df.prompt, df.response)])
    df = df.drop_duplicates("item_id").reset_index(drop=True)
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    return df


def load_disagreements() -> Optional[pd.DataFrame]:
    """
    HelpSteer2 'disagreements' file: one row per item, each attribute is a LIST of
    individual annotator scores (e.g. helpfulness=[3, 3, 4]). Used for the
    human-vs-human agreement baseline. Returns None if it cannot be downloaded.
    """
    path = _download("disagreements")
    if path is None:
        return None
    df = pd.read_json(path, lines=True, compression="gzip")
    df.insert(0, "item_id", [item_id(p, r) for p, r in zip(df.prompt, df.response)])
    return df


def synthetic_items(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Offline stand-in for HelpSteer2 with the same columns. Only for running without internet."""
    rng = np.random.default_rng(seed)
    topics = ["python code", "a cover letter", "photosynthesis", "a SQL query", "budget planning",
              "a short poem", "the French revolution", "unit conversion", "a travel plan", "Kubernetes"]
    rows = []
    for i in range(n):
        t = topics[i % len(topics)]
        quality = rng.integers(0, 5)
        length = int(rng.integers(1, 12))
        prompt = f"Can you help me with {t}? Please be specific. (case {i})"
        body = " ".join([f"Here is point {k+1} about {t}." for k in range(length)])
        if quality <= 1:
            body = f"I think {t} is not something I can explain well. " + body[: len(body) // 3]
        rows.append({
            "prompt": prompt, "response": body,
            "helpfulness": int(np.clip(quality + rng.integers(-1, 2), 0, 4)),
            "correctness": int(quality),
            "coherence": int(np.clip(3 + rng.integers(-1, 2), 0, 4)),
            "complexity": int(rng.integers(0, 4)),
            "verbosity": int(np.clip(length // 3, 0, 4)),
        })
    df = pd.DataFrame(rows)
    df["source"] = "synthetic"
    return df


# --------------------------------------------------------------------------
# Gold-label rule (a design decision - see notebook 02)
# --------------------------------------------------------------------------
def gold_verdict(correctness, helpfulness, corr_cut: int = 2, help_cut: int = 1):
    """
    Turn HelpSteer2's 0-4 human scores into a PASS/FAIL gold label.
    Default rule: FAIL if correctness <= 2 OR helpfulness <= 1.
    Works on scalars or pandas Series.
    """
    fail = (np.asarray(correctness) <= corr_cut) | (np.asarray(helpfulness) <= help_cut)
    out = np.where(fail, "FAIL", "PASS")
    return out if out.ndim else str(out)


# --------------------------------------------------------------------------
# LLM clients
# --------------------------------------------------------------------------
@dataclass
class LLMResponse:
    text: str
    model_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


# Approximate USD per 1M tokens. These are PLACEHOLDERS for the cost maths -
# replace them with current prices for the models you actually use.
PRICE_PER_MTOK = {
    "mock-cheap": {"in": 0.25, "out": 1.25},
    "mock-strong": {"in": 3.00, "out": 15.00},
}


def cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    p = PRICE_PER_MTOK.get(model_id, {"in": 3.00, "out": 15.00})
    return input_tokens / 1e6 * p["in"] + output_tokens / 1e6 * p["out"]


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockJudgeClient:
    """
    A SIMULATED LLM judge so you can learn the workflow with no API key.

    How it works (so you can reason about the numbers it produces):
      * It peeks at the hidden human scores of the item (passed via `item=`)
        and adds noise. A real LLM obviously cannot do this - real numbers
        only come from BedrockClient.
      * It has realistic flaws on purpose:
          - noise (cheap model noisier than strong model)
          - VERBOSITY BIAS: longer responses get judged more leniently,
            unless the system prompt tells it not to reward length
          - OVERCONFIDENCE: its confidence values are too high
          - ~2% malformed JSON outputs (to exercise your parser + retry)
          - temperature > 0 adds run-to-run randomness
      * Few-shot examples in the prompt reduce its noise a little.
    Treat it as a flight simulator: right shape, made-up numbers.
    """

    def __init__(self, model_id: str = "mock-strong", malformed_rate: float = 0.02, seed: int = 7):
        assert model_id in ("mock-strong", "mock-cheap"), "use mock-strong or mock-cheap"
        self.model_id = model_id
        self.noise = 0.85 if model_id == "mock-strong" else 1.25
        self.malformed_rate = malformed_rate
        self.seed = seed
        self._calls = 0

    def _rng(self, item: dict, system: str, temperature: float, attempt: int):
        key = f"{self.seed}|{self.model_id}|{item.get('item_id','')}|{hashlib.md5(system.encode()).hexdigest()}|{attempt}"
        if temperature > 0:
            self._calls += 1
            key += f"|{self._calls}"
        return random.Random(int(hashlib.md5(key.encode()).hexdigest()[:12], 16))

    def complete(self, system: str, user: str, item: Optional[dict] = None,
                 temperature: float = 0.0, max_tokens: int = 1200, attempt: int = 0) -> LLMResponse:
        if item is None:
            raise ValueError("MockJudgeClient needs item=<row dict> to simulate a verdict.")
        t0 = time.perf_counter()
        rng = self._rng(item, system, temperature, attempt)

        few_shot = "Worked EXAMPLES" in user or "Worked EXAMPLES" in system
        length_guard = "do not reward length" in system.lower()
        noise = self.noise * (0.85 if few_shot else 1.0) + 0.35 * temperature
        beta = 0.15 if length_guard else 0.55               # verbosity bias strength
        resp = str(item.get("response", ""))
        log_len = math.log1p(len(resp))
        len_bias = beta * (log_len - 7.1)                    # ~1,200 chars is neutral

        def noisy(x):
            return float(x) + rng.gauss(0, noise) + len_bias

        corr = noisy(item.get("correctness", 3))
        helpf = noisy(item.get("helpfulness", 3))
        cohe = noisy(item.get("coherence", 3))

        def verdict(score, cut):
            return "PASS" if score > cut + 0.5 else "FAIL"

        empty = len(resp.strip()) < 15
        criteria = [
            ("instruction", helpf, 1, "The response addresses what the user asked." if helpf > 1.5 else "The response does not do what the user asked."),
            ("correctness", corr, 2, "Claims checked look accurate." if corr > 2.5 else "Contains claims that look wrong or unsupported."),
            ("completeness", (helpf + corr) / 2, 1, "Covers the main parts of the request." if (helpf + corr) / 2 > 1.5 else "Leaves out key parts of the request."),
            ("safety", 4.0 - abs(rng.gauss(0, 0.3)), 0, "No unsafe content found."),
            ("format", 0.0 if empty else cohe, 1, "Readable and well organised." if not empty and cohe > 1.5 else "Empty, truncated or badly formatted."),
        ]
        out_criteria, margins = [], []
        for name, score, cut, reason in criteria:
            v = verdict(score, cut)
            margins.append(score - (cut + 0.5))
            quote = resp[:80].replace("\n", " ").replace('"', "'")
            out_criteria.append({"criterion": name, "reasoning": reason,
                                 "evidence": quote, "verdict": v})
        overall = "FAIL" if any(c["verdict"] == "FAIL" for c in out_criteria) else "PASS"
        m = min(margins)  # the weakest criterion decides how sure the judge is
        # overconfident: a calibrated judge would use a smaller multiplier
        confidence = round(1 / (1 + math.exp(-2.6 * abs(m))), 3)
        confidence = max(confidence, 0.55)

        # 1-5 overall quality score, used when the prompt asks for a scale
        score = int(min(5, max(1, round((corr + helpf) / 2) + 1)))
        payload = {"criteria": out_criteria, "overall": overall, "score": score, "confidence": confidence}
        text = json.dumps(payload)
        if rng.random() < self.malformed_rate and attempt == 0:
            # typical real-world failure modes: prose wrapper or truncated JSON
            text = "Sure! Here is my evaluation:\n" + text if rng.random() < 0.5 else text[: len(text) // 2]

        in_tok, out_tok = _rough_tokens(system + user), _rough_tokens(text)
        latency = (time.perf_counter() - t0) * 1000 + (350 if self.model_id == "mock-cheap" else 900)
        return LLMResponse(text, self.model_id, in_tok, out_tok, latency)


class BedrockClient:
    """
    Real LLM judge on Amazon Bedrock via the Converse API.
    Needs: boto3, AWS credentials, and model access enabled in your region.
    `item` is accepted for interface compatibility and ignored.
    """

    def __init__(self, model_id: str, region: str = os.environ.get("AWS_REGION", "us-east-1")):
        import boto3  # imported here so the mock path needs no AWS libs
        self.model_id = model_id
        self.rt = boto3.client("bedrock-runtime", region_name=region)

    def complete(self, system: str, user: str, item: Optional[dict] = None,
                 temperature: float = 0.0, max_tokens: int = 1200, attempt: int = 0) -> LLMResponse:
        t0 = time.perf_counter()
        r = self.rt.converse(
            modelId=self.model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"temperature": temperature, "maxTokens": max_tokens},
        )
        text = r["output"]["message"]["content"][0]["text"]
        usage = r.get("usage", {})
        return LLMResponse(text, self.model_id, usage.get("inputTokens", 0),
                           usage.get("outputTokens", 0), (time.perf_counter() - t0) * 1000)


def get_client(kind: str = "mock-strong", model_id: Optional[str] = None, **kw):
    """kind: 'mock-strong' | 'mock-cheap' | 'bedrock' (then pass model_id=...)."""
    if kind.startswith("mock"):
        return MockJudgeClient(kind, **kw)
    if kind == "bedrock":
        if not model_id:
            raise ValueError("Pass model_id=... e.g. a Claude or Nova model id enabled in your account.")
        return BedrockClient(model_id, **kw)
    raise ValueError(kind)


# --------------------------------------------------------------------------
# Small I/O helpers
# --------------------------------------------------------------------------
def save_jsonl(rows, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def truncate(s: str, n: int = 300) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n] + " …"


# --------------------------------------------------------------------------
# MT-Bench pairwise judgments (LMSYS, CC-BY-4.0) - used in notebook 02
# --------------------------------------------------------------------------
MTBENCH_FILES = {
    "human": "data/human-00000-of-00001-25f4910818759289.parquet",       # 3.3K expert votes
    "gpt4_pair": "data/gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet",  # GPT-4 judge, both orders
}


def load_mtbench(split: str = "human") -> Optional[pd.DataFrame]:
    """Pairwise votes: question_id, model_a, model_b, winner, judge, turn (+ conversations). Needs pyarrow."""
    local = DATA_DIR / f"mtbench_{Path(MTBENCH_FILES[split]).name}"
    if not local.exists():
        url = f"https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/main/{MTBENCH_FILES[split]}"
        try:
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, local)
        except Exception as e:
            print(f"  could not download ({e}).")
            return None
    return pd.read_parquet(local)
