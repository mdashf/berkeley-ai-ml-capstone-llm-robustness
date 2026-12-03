"""Send the frozen prompts to the model endpoints and record the raw responses.

Usage (from the repository root):
    python scripts/collect_responses.py --input <frozen grid csv> --out data/recollected.csv          # dry run, no calls
    GROQ_API_KEY=... GEMINI_API_KEY=... python scripts/collect_responses.py --input ... --out ... --live

API keys are read from environment variables only; no key is stored in this repository.
The analysis uses the frozen responses in data/. A new run will not reproduce them exactly:
hosted model versions change and sampling is not guaranteed to be deterministic.
Each recorded response is scored with scripts/scoring.py (the same rule that produced the
frozen labels; see scripts/check_scoring.py).
"""
import argparse, csv, json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import parse_answer, is_correct

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"


def _post(url, payload, headers):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def call(provider, model_id, prompt, max_tokens):
    """Return (text, finish_reason, usage_json) for one prompt."""
    if provider == "groq":
        key = os.environ["GROQ_API_KEY"]
        body = _post(GROQ_URL, {"model": model_id, "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": int(max_tokens)}, {"Authorization": f"Bearer {key}"})
        ch = body["choices"][0]
        return ch["message"].get("content") or "", ch.get("finish_reason") or "", json.dumps(body.get("usage", {}))
    if provider == "gemini":
        key = os.environ["GEMINI_API_KEY"]
        body = _post(GEMINI_URL.format(model=model_id, key=key),
                     {"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"maxOutputTokens": int(max_tokens)}}, {})
        cand = body["candidates"][0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
        return text, cand.get("finishReason", ""), json.dumps(body.get("usageMetadata", {}))
    raise ValueError(f"unknown provider {provider}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="frozen grid CSV (prompt, provider, model_id, token_budget, benchmark, reference_answer)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--live", action="store_true", help="make real API calls (default: dry run)")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between calls")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.input, encoding="utf-8")))
    print(f"{len(rows)} prompts; live={a.live}")
    fields = ["observation_id", "model_tag", "provider", "model_id", "question_id", "benchmark", "condition",
              "latency_sec", "finish_reason", "usage", "raw_response", "parsed_answer", "correct", "error"]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            rec = {k: r.get(k, "") for k in ["observation_id", "model_tag", "provider", "model_id", "question_id", "benchmark", "condition"]}
            text, fin, use, err, dt = "", "", "", "", 0.0
            if a.live:
                t0 = time.time()
                try:
                    text, fin, use = call(r["provider"], r["model_id"], r["prompt"], r.get("token_budget") or 4096)
                except (urllib.error.URLError, KeyError, IndexError, ValueError) as e:
                    err = f"{type(e).__name__}: {e}"
                dt = round(time.time() - t0, 3)
                time.sleep(a.pause)
            p = parse_answer(text, r["benchmark"])
            rec.update(latency_sec=dt, finish_reason=fin, usage=use, raw_response=text, parsed_answer=p,
                       correct=is_correct(p, r["reference_answer"], r["benchmark"]) if a.live else "", error=err)
            w.writerow(rec)
    print("written", a.out)


if __name__ == "__main__":
    main()
