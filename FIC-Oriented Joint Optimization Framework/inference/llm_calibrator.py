# inference/llm_calibrator.py
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from openai import OpenAI, APIError, APIConnectionError, RateLimitError
except ImportError:  # pragma: no cover - handled at runtime
    OpenAI = None

    class APIError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    class RateLimitError(Exception):
        pass


PROMPT_VERSION = 9


class LLMCalibrator:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1600,
        request_interval: float = 0.0,
        w_F: float = 0.4,
        w_I: float = 0.3,
        w_C: float = 0.3,
        cache_path: Optional[str] = None,
        verify_connection: bool = False,
        include_predictions: bool = True,
    ):
        if OpenAI is None:
            raise ImportError(
                "The `openai` package is not installed. Please install it before running the real LLM calibration pipeline."
            )

        resolved_api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError("LLM API key not provided. Set DEEPSEEK_API_KEY or OPENAI_API_KEY before calibration.")

        self.api_key = resolved_api_key
        self.model_name = model_name or os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.request_interval = request_interval
        self.w_F, self.w_I, self.w_C = w_F, w_I, w_C
        self.include_predictions = include_predictions
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, Any] = {}
        self.last_error_count = 0
        self.last_fallback_count = 0
        self.last_error_messages: List[str] = []
        self.last_cache_hit = False
        self.last_batch_result: Dict[str, Any] = {}

        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

        print(f"Initializing LLM calibrator with model: {self.model_name}, base_url: {self.base_url}")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        if verify_connection:
            try:
                self.client.models.list()
                print("  -> API connection successful.")
            except Exception as exc:
                print(f"  -> API connection failed: {exc}")

    def _make_cache_key(
        self,
        state: Dict,
        policy: List[Tuple[int, int, int]],
        mu_F: float,
        mu_I: float,
        mu_C: float,
        sigma_total: float,
    ) -> str:
        payload = {
            "prompt_version": PROMPT_VERSION,
            "model_name": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "include_predictions": self.include_predictions,
            "state": state,
            "policy": policy,
            "mu_F": round(float(mu_F), 6),
            "mu_I": round(float(mu_I), 6),
            "mu_C": round(float(mu_C), 6),
            "sigma_total": round(float(sigma_total), 6),
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _make_batch_cache_key(
        self,
        state: Dict,
        policies: List[List[object]],
        predictions: List[Tuple[float, float, float, float]],
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        payload = {
            "prompt_version": PROMPT_VERSION,
            "mode": "compressed_batch_reranking",
            "model_name": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "include_predictions": self.include_predictions,
            "state": state,
            "policies": policies,
            "predictions": [
                [round(float(mu_f), 6), round(float(mu_i), 6), round(float(mu_c), 6), round(float(sigma), 6)]
                for mu_f, mu_i, mu_c, sigma in predictions
            ],
            "candidate_ids": [
                str(item.get("candidate_id", index + 1))
                for index, item in enumerate(candidates or [])
            ],
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")

    def _build_state_summary(self, state: Dict) -> str:
        fic = state.get("fic_scores", {})
        avg_ontime = state.get("avg_ontime_rate", 0.5)
        gini = state.get("gini_coefficient", 0.0)
        tps = state.get("tps", 0)
        latency = state.get("latency", 0)
        queue = state.get("queue_length", 0)
        avg_reward_gap = state.get("avg_reward_gap", 0.0)
        avg_fairness_gap = state.get("avg_fairness_gap", 0.0)
        fairness_focus = ", ".join(state.get("fairness_focus", [])[:4]) or "None"
        incentive_focus = ", ".join(state.get("incentive_focus", [])[:4]) or "None"
        summary = (
            f"Current F-score: {fic.get('F', 50):.1f}, I-score: {fic.get('I', 50):.1f}, C-score: {fic.get('C', 50):.1f}\n"
            f"Average on-time rate: {avg_ontime:.3f}, Transaction volume Gini: {gini:.3f}\n"
            f"TPS: {tps:.1f}, Confirmation latency: {latency:.2f}s, Pending queue: {queue}\n"
            f"Average fairness gap: {avg_fairness_gap:.3f}, Average incentive reward gap: {avg_reward_gap:.3f}\n"
            f"Fairness repair candidates: {fairness_focus}\n"
            f"Incentive repair candidates: {incentive_focus}"
        )
        return summary

    def _build_policy_description(self, policy: List[object]) -> str:
        desc_lines = []
        for i, item in enumerate(policy, 1):
            if isinstance(item, dict):
                tx_type = item.get("type")
                target = item.get("target")
                amplitude = item.get("amplitude")
                if tx_type == "F":
                    action = f"Allocate additional orders to entity {target} with amplitude {amplitude}"
                elif tx_type == "I":
                    if isinstance(amplitude, (list, tuple)) and len(amplitude) >= 2:
                        action = f"Apply incentive {amplitude[0]}={amplitude[1]} to entity {target}"
                    else:
                        action = f"Apply incentive amplitude {amplitude} to entity {target}"
                elif tx_type == "C":
                    action = f"Set system parameter {target} to {amplitude}"
                else:
                    action = f"Apply action {item}"
                desc_lines.append(f"{i}. {action}")
                continue

            tx_type, target_id, amp_id = item
            if tx_type == 0:
                action = f"Allocate {amp_id + 1} additional orders to entity {target_id}"
            elif tx_type == 1:
                action = f"Boost order priority by {amp_id * 10}% for entity {target_id}"
            else:
                if target_id == 0:
                    action = f"Adjust block size by {(amp_id - 2) * 200} (current 2500)"
                else:
                    action = f"Adjust consensus threshold by {(amp_id - 2) * 2} (current 19.2)"
            desc_lines.append(f"{i}. {action}")
        return "\n".join(desc_lines)

    def _level(self, value: float, low: float, high: float) -> str:
        value = float(value)
        if value >= high:
            return "high"
        if value >= low:
            return "medium"
        return "low"

    def _infer_primary_bottleneck(self, state: Dict) -> tuple[str, str]:
        scenario = str(state.get("scenario", "") or "")
        if scenario.startswith("FIC"):
            return "FIC balance", "maximize the minimum improvement across F, I, and C"
        if scenario.startswith("F_"):
            return "Fairness", "repair allocation fairness while preserving I and C"
        if scenario.startswith("I_"):
            return "Incentive", "repair reward alignment while preserving F and C"
        if scenario.startswith("C_"):
            return "Competitiveness", "relieve blockchain congestion while preserving F and I"
        fic = state.get("fic_scores", {}) or {}
        values = {
            "Fairness": float(fic.get("F", 50.0)),
            "Incentive": float(fic.get("I", 50.0)),
            "Competitiveness": float(fic.get("C", 50.0)),
        }
        primary = min(values, key=values.get)
        return primary, f"repair {primary.lower()} without creating a new FIC violation"

    def _build_batch_state_summary(self, state: Dict) -> str:
        fic = state.get("fic_scores", {}) or {}
        perf_tps = float(state.get("tps", 0.0) or 0.0)
        perf_latency = float(state.get("latency", 0.0) or 0.0)
        perf_queue = float(state.get("queue_length", 0.0) or 0.0)
        avg_fairness_gap = float(state.get("avg_fairness_gap", 0.0) or 0.0)
        avg_reward_gap = float(state.get("avg_reward_gap", 0.0) or 0.0)
        primary, direction = self._infer_primary_bottleneck(state)
        fic_values = {
            "Fairness": float(fic.get("F", 50.0)),
            "Incentive": float(fic.get("I", 50.0)),
            "Competitiveness": float(fic.get("C", 50.0)),
        }
        ranked_bottlenecks = sorted(fic_values.items(), key=lambda item: item[1])
        secondary = ranked_bottlenecks[1][0] if len(ranked_bottlenecks) > 1 else "None"
        fairness_focus = ", ".join(map(str, state.get("fairness_focus", [])[:4])) or "None"
        incentive_focus = ", ".join(map(str, state.get("incentive_focus", [])[:4])) or "None"
        congestion_score = max(perf_queue / 800.0, perf_latency / 8.0)
        return (
            f"Scenario: {state.get('scenario', 'unknown')}\n"
            f"F-score: {float(fic.get('F', 50.0)):.2f}; I-score: {float(fic.get('I', 50.0)):.2f}; C-score: {float(fic.get('C', 50.0)):.2f}\n"
            f"Primary bottleneck: {primary}\n"
            f"Secondary bottleneck: {secondary}\n"
            f"Fairness gap: {self._level(avg_fairness_gap, 0.05, 0.15)} ({avg_fairness_gap:.3f})\n"
            f"Incentive gap: {self._level(avg_reward_gap, 0.50, 2.00)} ({avg_reward_gap:.3f})\n"
            f"Blockchain congestion: {self._level(congestion_score, 0.35, 0.75)}\n"
            f"TPS: {perf_tps:.2f}; Latency: {perf_latency:.2f}s; Queue: {perf_queue:.0f}\n"
            f"Fairness focus targets: {fairness_focus}\n"
            f"Incentive focus targets: {incentive_focus}"
        )

    def _compact_policy_description(self, policy: List[object]) -> str:
        parts: List[str] = []
        for item in policy:
            if isinstance(item, dict):
                tx_type = item.get("type", "?")
                target = item.get("target", "?")
                amplitude = item.get("amplitude", "?")
                if isinstance(amplitude, (list, tuple)):
                    amplitude = ":".join(map(str, amplitude))
                parts.append(f"{tx_type}:{target}={amplitude}")
            else:
                try:
                    tx_type, target_id, amp_id = item
                    parts.append(f"{tx_type}:{target_id}={amp_id}")
                except Exception:
                    parts.append(str(item))
        return "; ".join(parts) if parts else "NOOP"

    def _build_candidate_table(
        self,
        policies: List[List[object]],
        predictions: List[Tuple[float, float, float, float]],
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        rows: List[str] = []
        candidates = candidates or [{} for _ in policies]
        for index, (policy, prediction) in enumerate(zip(policies, predictions), start=1):
            candidate = candidates[index - 1] if index - 1 < len(candidates) else {}
            candidate_id = str(candidate.get("candidate_id", index))
            mu_f, mu_i, mu_c, sigma_total = prediction
            utility = self.w_F * float(mu_f) + self.w_I * float(mu_i) + self.w_C * float(mu_c)
            p_strict = float(candidate.get("p_strict", candidate.get("predicted_strict_success", 0.0)) or 0.0)
            violation_risk = float(candidate.get("violation_risk", 0.0) or 0.0)
            contract_valid_prob = float(candidate.get("contract_valid_prob", 1.0) or 1.0)
            action_mix = (
                f"F={sum(1 for action in policy if isinstance(action, dict) and action.get('type') == 'F')},"
                f"I={sum(1 for action in policy if isinstance(action, dict) and action.get('type') == 'I')},"
                f"C={sum(1 for action in policy if isinstance(action, dict) and action.get('type') == 'C')}"
            )
            rows.append(
                f"Candidate {candidate_id}:\n"
                f"- Policy actions: {self._compact_policy_description(policy)}\n"
                f"- Predicted ΔF: {float(mu_f):.3f}\n"
                f"- Predicted ΔI: {float(mu_i):.3f}\n"
                f"- Predicted ΔC: {float(mu_c):.3f}\n"
                f"- Predicted utility: {utility:.3f}\n"
                f"- p(strict): {p_strict:.3f}\n"
                f"- Violation risk: {violation_risk:.3f}\n"
                f"- Contract-valid probability: {contract_valid_prob:.3f}\n"
                f"- Uncertainty: {float(sigma_total):.3f}\n"
                f"- Policy size: {len(policy)}\n"
                f"- Action mix: {action_mix}"
            )
        return "\n\n".join(rows)

    def _build_batch_prompt(
        self,
        state: Dict,
        policies: List[List[object]],
        predictions: List[Tuple[float, float, float, float]],
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        state_summary = self._build_batch_state_summary(state)
        candidate_table = self._build_candidate_table(policies, predictions, candidates)
        return f"""
You are an industrial blockchain governance auditor for supply-chain operations.

Task:
Rank the given candidate policies and select the best one.
Do not generate new policies.
Do not modify policies.
Do not estimate post-execution outcomes.
Use only the provided system state, candidate descriptions, predicted diagnostics, and execution-risk indicators.

Current state:
{state_summary}

F-I-C meaning:
F = fairness of allocation and participation opportunity.
I = incentive effectiveness and reward alignment.
C = competitiveness and blockchain operational efficiency.

Selection rule:
Choose the candidate that best repairs the diagnosed bottleneck while preserving all three F-I-C dimensions.
Do not simply choose the highest predicted utility.
Predicted deltas are model-side estimates, not ground truth.
Prefer candidates with:
- positive ΔF, ΔI, and ΔC;
- stronger repair of the primary bottleneck;
- lower violation risk;
- higher contract-valid probability;
- lower uncertainty;
- compact, interpretable, non-conflicting actions;
- actions aligned with fairness/incentive focus targets.

Scenario-specific priority:
- F_conflict: prioritize ΔF while keeping ΔI and ΔC non-negative.
- I_conflict: prioritize ΔI while keeping ΔF and ΔC non-negative.
- C_conflict: prioritize ΔC and congestion relief while keeping ΔF and ΔI non-negative.
- FIC_conflict: prioritize the strongest minimum improvement across ΔF, ΔI, and ΔC.
- no_conflict: prefer conservative, compact policies that preserve stability.

Candidates:
{candidate_table}

Return only valid JSON:
{{
  "best_candidate_id": "<id>",
  "ranking": ["<id1>", "<id2>", "..."],
  "reason": "one concise sentence",
  "execution_risk": "low|medium|high",
  "risk_flags": ["none"]
}}
"""

    def _extract_json_object(self, content: str) -> Dict[str, Any]:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
        start = content.find("{")
        end = content.rfind("}")
        if start >= 0 and end > start:
            return json.loads(content[start : end + 1])
        raise json.JSONDecodeError("No JSON object found in model output", content, 0)

    def _build_prompt(
        self,
        state: Dict,
        policy: List[Tuple[int, int, int]],
        mu_F: float,
        mu_I: float,
        mu_C: float,
        sigma_total: float,
    ) -> str:
        state_summary = self._build_state_summary(state)
        policy_desc = self._build_policy_description(policy)
        utility = self.w_F * mu_F + self.w_I * mu_I + self.w_C * mu_C
        if self.include_predictions:
            prompt = f"""
You are ranking one candidate intervention for a blockchain-enabled supply chain.
Your task is strict-FIC calibration rather than pure utility maximization.
Score higher only when the policy is likely to improve Fairness (F), Incentive effectiveness (I), and Competitiveness (C) together.
Strongly penalize policies that clearly sacrifice one dimension, especially when Delta F or Delta I is negative or near-zero with no operational rationale.
Prefer coordinated F+I+C policies that:
1. send fairness actions to under-served but reliable entities,
2. send incentive actions to high-contribution but under-rewarded entities,
3. use one decisive consensus adjustment instead of many control tweaks.
Treat Delta F or Delta I below about 0.10 as weak when the policy has no clear industrial logic, but do not over-penalize a candidate if Delta I stays positive and the policy is simpler, uses fewer conflicting actions, or improves coordination by one decisive consensus adjustment.
Do not require an explicit incentive action if the policy still keeps Delta I positive through cleaner coordination and reduced congestion.
When two candidates have similar predicted Delta F and Delta I, prefer the one with cleaner execution, fewer unnecessary reward edits, fewer simultaneous control changes, and stronger competitiveness gain.

Return ONLY one JSON object with this schema:
{{"score": integer from 0 to 100, "reason": "one short sentence"}}

Current system state:
{state_summary}

Candidate policy:
{policy_desc}

Predicted Delta F: {mu_F:.4f}
Predicted Delta I: {mu_I:.4f}
Predicted Delta C: {mu_C:.4f}
Predicted utility: {utility:.4f}
Prediction uncertainty: {sigma_total:.4f}

Output only the JSON object.
"""
        else:
            prompt = f"""
You are ranking one candidate intervention for a blockchain-enabled supply chain.
Your task is to judge whether this policy is industrially likely to improve Fairness (F), Incentive effectiveness (I), and Competitiveness (C) together.
You must reason only from the current system state and the policy semantics below. Do not assume access to any hidden predictor.
Because you do not have model-based Delta estimates, be conservative: prefer policies that are compact, easy to justify operationally, and unlikely to over-adjust the system.
Score higher only when the policy is likely to:
1. repair unfair allocation by sending fairness actions to under-served but reliable entities,
2. repair weak incentives by sending incentive actions to high-contribution but under-rewarded entities,
3. improve competitiveness with one decisive and scenario-matched consensus adjustment instead of many conflicting tweaks.
Strongly penalize policies that:
- ignore both fairness and incentive repair signals,
- overuse control changes,
- apply scattered actions without a clear industrial rationale,
- concentrate on competitiveness while leaving fairness or incentives plausibly unimproved.
Prefer compact, coordinated F+I+C policies over noisy policies with many unrelated edits.
When two candidates appear similarly reasonable, prefer the one with:
- fewer total edits,
- no more than one consensus adjustment,
- no more than one fairness target and one incentive target unless the state clearly demands otherwise,
- smaller and easier-to-justify control changes instead of aggressive block-size jumps.

Return ONLY one JSON object with this schema:
{{"score": integer from 0 to 100, "reason": "one short sentence"}}

Current system state:
{state_summary}

Candidate policy:
{policy_desc}

Output only the JSON object.
"""
        return prompt

    def _calibrate_single(
        self,
        state: Dict,
        policy: List[Tuple[int, int, int]],
        mu_F: float,
        mu_I: float,
        mu_C: float,
        sigma_total: float,
        max_retries: int = 3,
    ) -> float:
        cache_key = self._make_cache_key(state, policy, mu_F, mu_I, mu_C, sigma_total)
        if cache_key in self._cache:
            return float(self._cache[cache_key])

        prompt = self._build_prompt(state, policy, mu_F, mu_I, mu_C, sigma_total)
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are an expert in supply chain blockchain optimization."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                )
                if response is None or getattr(response, "choices", None) is None or len(response.choices) == 0:
                    raise ValueError("Malformed API response: missing choices")
                message = response.choices[0].message
                content = message.content or getattr(message, "reasoning_content", None)
                if not content or not content.strip():
                    raise ValueError("Empty response from API")
                print(f"  -> Raw response (attempt {attempt + 1}): {content[:200]}...")
                try:
                    result = json.loads(content)
                    score = float(result.get("score", 50))
                    bounded = min(100.0, max(0.0, score))
                    self._cache[cache_key] = bounded
                    self._save_cache()
                    return bounded
                except json.JSONDecodeError as exc:
                    score_match = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', content, flags=re.IGNORECASE)
                    if score_match:
                        score = float(score_match.group(1))
                        bounded = min(100.0, max(0.0, score))
                        self._cache[cache_key] = bounded
                        self._save_cache()
                        return bounded
                    score_match = re.search(r"score[^0-9]{0,20}(\d+(?:\.\d+)?)", content, flags=re.IGNORECASE)
                    if score_match:
                        score = float(score_match.group(1))
                        bounded = min(100.0, max(0.0, score))
                        self._cache[cache_key] = bounded
                        self._save_cache()
                        return bounded
                    raise ValueError(f"JSON decode failed and no number found: {exc}")
            except (APIError, APIConnectionError, RateLimitError, ValueError) as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.last_error_count += 1
                self.last_error_messages.append(message)
                print(f"  -> LLM call error (attempt {attempt + 1}): {message}")
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"  -> Retrying in {wait} seconds...")
                    time.sleep(wait)
                else:
                    self.last_fallback_count += 1
                    print("  -> All retries failed, returning default score 50 and marking API fallback")
                    return 50.0
        return 50.0

    def calibrate_batch(
        self,
        state: Dict,
        policies: List[List[Tuple[int, int, int]]],
        predictions: List[Tuple[float, float, float, float]],
    ) -> List[float]:
        self.last_error_count = 0
        self.last_fallback_count = 0
        self.last_error_messages = []
        scores = []
        for idx, (policy, (mu_F, mu_I, mu_C, sigma_total)) in enumerate(zip(policies, predictions)):
            print(f"  -> Calibrating policy {idx + 1}/{len(policies)}...")
            score = self._calibrate_single(state, policy, mu_F, mu_I, mu_C, sigma_total)
            scores.append(score)
            if self.request_interval > 0:
                time.sleep(self.request_interval)
        return scores

    def select_policy_with_batch_ranking(
        self,
        state: Dict,
        policies: List[List[object]],
        predictions: List[Tuple[float, float, float, float]],
        candidates: Optional[List[Dict[str, Any]]] = None,
        max_retries: int = 3,
    ) -> Tuple[int, List[float], Dict[str, Any]]:
        self.last_error_count = 0
        self.last_fallback_count = 0
        self.last_error_messages = []
        self.last_cache_hit = False
        self.last_batch_result = {}
        if not policies:
            return 0, [], {"llm_api_status": "empty_pool", "ranking": []}

        cache_key = self._make_batch_cache_key(state, policies, predictions, candidates)
        cached = self._cache.get(cache_key)
        if isinstance(cached, dict) and "best_index" in cached:
            self.last_cache_hit = True
            self.last_batch_result = dict(cached)
            return int(cached["best_index"]), list(map(float, cached.get("scores", []))), dict(cached)

        prompt = self._build_batch_prompt(state, policies, predictions, candidates)
        candidate_ids = [
            str(item.get("candidate_id", index))
            for index, item in enumerate(candidates or [{} for _ in policies])
        ]
        id_to_index = {candidate_id: index for index, candidate_id in enumerate(candidate_ids)}

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an industrial blockchain governance auditor for supply-chain operations. Output only valid JSON.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=min(int(self.max_tokens), 1200),
                    response_format={"type": "json_object"},
                )
                if response is None or getattr(response, "choices", None) is None or len(response.choices) == 0:
                    raise ValueError("Malformed API response: missing choices")
                message = response.choices[0].message
                content = message.content or getattr(message, "reasoning_content", None)
                if not content or not content.strip():
                    raise ValueError("Empty response from API")
                print(f"  -> Raw batch response (attempt {attempt + 1}): {content[:300]}...")
                result = self._extract_json_object(content)
                ranking_raw = result.get("ranking", [])
                if not isinstance(ranking_raw, list):
                    ranking_raw = []
                ranking = [str(item) for item in ranking_raw if str(item) in id_to_index]
                best_id = str(result.get("best_candidate_id", ranking[0] if ranking else candidate_ids[0]))
                if best_id not in id_to_index:
                    if ranking:
                        best_id = ranking[0]
                    else:
                        raise ValueError(f"Unknown best_candidate_id returned by LLM: {best_id}")
                for candidate_id in candidate_ids:
                    if candidate_id not in ranking:
                        ranking.append(candidate_id)
                scores = [0.0 for _ in candidate_ids]
                for rank, candidate_id in enumerate(ranking):
                    scores[id_to_index[candidate_id]] = float(100 - rank)
                semantic_score = result.get("industrial_semantic_score")
                try:
                    semantic_score_value = float(semantic_score)
                    scores[id_to_index[best_id]] = max(scores[id_to_index[best_id]], semantic_score_value)
                except Exception:
                    pass
                best_index = id_to_index[best_id]
                normalized = {
                    "best_index": best_index,
                    "best_candidate_id": best_id,
                    "ranking": ranking,
                    "scores": scores,
                    "reason": str(result.get("reason", result.get("primary_reason", "")))[:500],
                    "execution_risk": str(result.get("execution_risk", "unknown")),
                    "risk_flags": result.get("risk_flags", []),
                    "llm_api_status": "ok",
                    "llm_prompt_version": PROMPT_VERSION,
                    "llm_cache_hit": 0,
                }
                self._cache[cache_key] = normalized
                self._save_cache()
                self.last_batch_result = dict(normalized)
                return best_index, scores, normalized
            except (APIError, APIConnectionError, RateLimitError, ValueError, json.JSONDecodeError) as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.last_error_count += 1
                self.last_error_messages.append(message)
                print(f"  -> LLM batch call error (attempt {attempt + 1}): {message}")
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"  -> Retrying batch call in {wait} seconds...")
                    time.sleep(wait)
                else:
                    self.last_fallback_count += 1
                    fallback_scores = [50.0 for _ in policies]
                    fallback = {
                        "best_index": 0,
                        "best_candidate_id": candidate_ids[0],
                        "ranking": candidate_ids,
                        "scores": fallback_scores,
                        "reason": "LLM API failed; default fallback score used.",
                        "execution_risk": "unknown",
                        "risk_flags": ["llm_api_failure"],
                        "llm_api_status": "fallback_default_score",
                        "llm_prompt_version": PROMPT_VERSION,
                        "llm_cache_hit": 0,
                    }
                    self.last_batch_result = dict(fallback)
                    return 0, fallback_scores, fallback

        fallback_scores = [50.0 for _ in policies]
        fallback = {
            "best_index": 0,
            "best_candidate_id": candidate_ids[0],
            "ranking": candidate_ids,
            "scores": fallback_scores,
            "reason": "LLM API failed; default fallback score used.",
            "execution_risk": "unknown",
            "risk_flags": ["llm_api_failure"],
            "llm_api_status": "fallback_default_score",
            "llm_prompt_version": PROMPT_VERSION,
            "llm_cache_hit": 0,
        }
        self.last_batch_result = dict(fallback)
        return 0, fallback_scores, fallback

    def select_policy_with_voting(
        self,
        state: Dict,
        policies: List[List[Tuple[int, int, int]]],
        predictions: List[Tuple[float, float, float, float]],
        num_votes: int = 1,
    ) -> Tuple[int, List[float]]:
        all_scores = []
        best_indices = []
        print(f"  -> Starting {num_votes} LLM votes...")
        for vote_i in range(num_votes):
            print(f"     Vote {vote_i + 1}/{num_votes}: calling LLM...")
            scores = self.calibrate_batch(state, policies, predictions)
            all_scores.append(scores)
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            best_indices.append(best_idx)
            print(f"        Scores: {[f'{s:.2f}' for s in scores]}, best index: {best_idx + 1}")
            if vote_i < num_votes - 1 and self.request_interval > 0:
                time.sleep(self.request_interval)
        counter = Counter(best_indices)
        most_common_idx, count = counter.most_common(1)[0]
        print(f"  -> Voting result: best index {most_common_idx + 1} appeared {count}/{num_votes} times")
        avg_scores = [sum(scores[i] for scores in all_scores) / num_votes for i in range(len(policies))]
        return most_common_idx, avg_scores
