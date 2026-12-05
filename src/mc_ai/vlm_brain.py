"""Local VLM Brain (Ollama Qwen2.5-VL) + Self-Learning Memory Journal with periodic Sleep Reflection."""

from __future__ import annotations

import base64
import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set

import cv2
import numpy as np
import requests

from mc_ai.vlm_actions import VLM_ACTION_MAP, format_action_menu_for_prompt


@dataclass
class VLMDecision:
    observation: str
    thought: str
    goal: str
    action: str
    duration_sec: float
    new_memory: str = ""
    latency_sec: float = 0.0
    raw_text: str = ""


class SelfLearningMemoryJournal:
    """Persistent long-term memory journal & YouTube-ready thought log written by the AI itself."""

    def __init__(self, memory_dir: Path, max_long_term: int = 18):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.memory_dir / "journal_state.json"
        self.journal_md_path = self.memory_dir / "journal.md"
        self.thoughts_path = self.memory_dir / "thoughts.jsonl"
        self.max_long_term = max_long_term

        self.turn_count: int = 0
        self.total_ticks: int = 0
        self.sleep_cycles: int = 0
        self.long_term_rules: List[str] = []
        self.recent_experiences: Deque[str] = deque(maxlen=6)
        self.unlocked_achievements: Set[str] = set()
        self.recorded_clips: Set[str] = set()

    def load(self) -> bool:
        if not self.state_path.exists():
            return False
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.turn_count = int(data.get("turn_count", 0))
        self.total_ticks = int(data.get("total_ticks", 0))
        self.sleep_cycles = int(data.get("sleep_cycles", 0))
        self.long_term_rules = list(data.get("long_term_rules", []))
        self.recent_experiences = deque(data.get("recent_experiences", []), maxlen=6)
        self.unlocked_achievements = set(data.get("unlocked_achievements", []))
        self.recorded_clips = set(data.get("recorded_clips", []))
        return True

    def save(self) -> None:
        payload = {
            "turn_count": self.turn_count,
            "total_ticks": self.total_ticks,
            "sleep_cycles": self.sleep_cycles,
            "long_term_rules": self.long_term_rules,
            "recent_experiences": list(self.recent_experiences),
            "unlocked_achievements": sorted(self.unlocked_achievements),
            "recorded_clips": sorted(self.recorded_clips),
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)
        self._write_markdown()

    def add_memory(self, memory_text: str) -> bool:
        clean = " ".join(memory_text.strip().split())
        if len(clean) < 5:
            return False
        if clean in self.long_term_rules:
            return False
        self.long_term_rules.append(clean)
        if len(self.long_term_rules) > self.max_long_term * 2:
            self.long_term_rules = self.long_term_rules[-self.max_long_term * 2 :]
        return True

    def add_experience(self, summary: str) -> None:
        self.recent_experiences.append(summary)

    def log_thought(self, decision: VLMDecision, feedback: Dict[str, Any]) -> None:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "turn": self.turn_count,
            "ticks": self.total_ticks,
            "observation": decision.observation,
            "thought": decision.thought,
            "goal": decision.goal,
            "action": decision.action,
            "duration_sec": decision.duration_sec,
            "new_memory": decision.new_memory,
            "latency_sec": round(decision.latency_sec, 2),
            **feedback,
        }
        with self.thoughts_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _write_markdown(self) -> None:
        lines = [
            "# AI 자가 학습 생존 일지 (Self-Learning Survival Journal)",
            "",
            f"- 누적 사고 턴: **{self.turn_count:,}** | 누적 틱: **{self.total_ticks:,}** | 수면(기억 정리): **{self.sleep_cycles}회**",
            f"- 발견 업적({len(self.unlocked_achievements)}): {', '.join(sorted(self.unlocked_achievements)) or '없음'}",
            "",
            "## 스스로 깨달은 세계의 법칙 (장기 기억)",
        ]
        if self.long_term_rules:
            for idx, rule in enumerate(self.long_term_rules, 1):
                lines.append(f"{idx}. {rule}")
        else:
            lines.append("- 아직 기록된 발견이 없습니다.")
        lines.append("")
        lines.append("## 최근 경험")
        for exp in self.recent_experiences:
            lines.append(f"- {exp}")
        self.journal_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def format_for_prompt(self) -> str:
        rules = "\n".join(f"- {r}" for r in self.long_term_rules[-self.max_long_term :]) or "- (아직 없음: 직접 실험하며 알아내야 함)"
        recent = "\n".join(f"- {e}" for e in self.recent_experiences) or "- (방금 이 세계에 처음 깨어남)"
        return f"[내가 스스로 깨달은 장기 기억]\n{rules}\n\n[방금 직전 경험들]\n{recent}"


SYSTEM_PROMPT = f"""너는 어떤 게임 공략도 모르는 낯선 3D 블록 세계에 처음 떨어진 호기심 많은 지성체(AI 탐험가)다.
중요한 규칙:
1. 사전에 알고 있는 게임 공략·조합법·엔딩 지식을 절대 언급하거나 전제하지 마라. 오직 지금 눈에 보이는 1인칭 화면과 네가 직접 실험해 얻은 [장기 기억]과 [직전 경험]만을 근거로 추론하고 행동해라.
2. 반드시 자연스러운 한국어로 관찰(observation), 속마음(thought), 단기 목표(goal)를 작성해라.
3. 벽이나 땅, 하늘만 보고 제자리에서 멈춰 있지 마라. 직전 행동으로 이동 거리가 거의 0m였다면 방향을 틀거나 점프해서 빠져나가라.
4. 눈에 띄는 나무 기둥, 블록, 움직이는 생명체, 동굴, 물, 밤의 위험 등을 보면 호기심을 갖고 가설을 세워 직접 실험(다가가기, 오래 캐기, 공격, 도망 등)해라.
5. 직접 실험해서 새로 알게 된 사실(예: 어떤 블록이 부서졌다, 앞이 막혀 돌아가야 한다, 동물이 도망갔다, 체력이 깎였다 등)이 있으면 반드시 new_memory에 짧은 한국어 1문장으로 기록해라. 완전히 반복되는 일상 이동일 때만 빈 문자열("")로 둬라.

선택 가능한 행동(action) 목록:
{format_action_menu_for_prompt()}

반드시 아래 JSON 키만 포함한 순수 JSON으로 응답해라 (예시 문구 그대로 복사 금지, 코드블록 금지):
{{
  "observation": "구체적으로 보이는 지형·나무·동물·하늘 등을 묘사한 한국어 1문장",
  "thought": "관찰과 기억을 바탕으로 다음 행동을 고른 이유 1~2문장 (한국어)",
  "goal": "짧은 현재 목표 (한국어)",
  "action": "행동 목록 중 정확한 영문 행동명 1개",
  "duration_sec": 1.5,
  "new_memory": "새로 깨달은 사실 1문장 또는 빈 문자열"
}}"""


class VLMBrain:
    """Queries a local Ollama multimodal model (e.g., qwen2.5vl:7b) on RTX 4080 Super."""

    def __init__(
        self,
        model: str = "qwen2.5vl:7b",
        ollama_url: str = "http://127.0.0.1:11434",
        image_width: int = 448,
        image_height: int = 252,
        timeout_sec: float = 120.0,
    ):
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.timeout_sec = float(timeout_sec)

    def check_ready(self) -> None:
        import os
        import shutil
        import subprocess

        try:
            resp = requests.get(f"{self.ollama_url}/api/tags", timeout=3)
            resp.raise_for_status()
        except Exception:
            ollama_bin = shutil.which("ollama") or str(
                Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
            )
            if Path(ollama_bin).exists():
                print("Starting local Ollama server...", flush=True)
                subprocess.Popen(
                    [ollama_bin, "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                for _ in range(15):
                    time.sleep(1.0)
                    try:
                        resp = requests.get(f"{self.ollama_url}/api/tags", timeout=2)
                        if resp.ok:
                            break
                    except Exception:
                        continue
            resp = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            resp.raise_for_status()

        models = [m.get("name", "") for m in resp.json().get("models", [])]
        if not any(self.model in m for m in models):
            raise RuntimeError(
                f"Model '{self.model}' not found in Ollama. Run `ollama pull {self.model}`. Available: {models}"
            )

    def warmup(self) -> float:
        """Preload the VLM into GPU VRAM so Turn #1 responds immediately."""
        t0 = time.perf_counter()
        dummy = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)
        b64 = self._encode_image_b64(dummy)
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "options": {"num_predict": 16},
            "messages": [{"role": "user", "content": 'Reply {"ok":true}', "images": [b64]}],
        }
        resp = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=180)
        resp.raise_for_status()
        return time.perf_counter() - t0

    def _encode_image_b64(self, frame_rgb: np.ndarray) -> str:
        resized = cv2.resize(frame_rgb, (self.image_width, self.image_height), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("Failed to encode image for VLM")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _parse_json_safe(text: str) -> Dict[str, Any]:
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
        return {}

    def decide(
        self,
        frame_rgb: np.ndarray,
        journal: SelfLearningMemoryJournal,
        status_text: str,
    ) -> VLMDecision:
        t0 = time.perf_counter()
        img_b64 = self._encode_image_b64(frame_rgb)
        user_prompt = (
            f"{journal.format_for_prompt()}\n\n"
            f"[현재 신체·감각 상태]\n{status_text}\n\n"
            "위 1인칭 화면을 보고 다음 행동을 JSON으로 결정해라."
        )

        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "options": {
                "temperature": 0.45,
                "num_predict": 220,
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt, "images": [img_b64]},
            ],
        }

        resp = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_sec)
        resp.raise_for_status()
        raw_content = resp.json().get("message", {}).get("content", "")
        parsed = self._parse_json_safe(raw_content)
        latency = time.perf_counter() - t0

        action = str(parsed.get("action", "walk_forward")).strip()
        if action not in VLM_ACTION_MAP:
            action = "walk_forward"

        try:
            dur = float(parsed.get("duration_sec", VLM_ACTION_MAP[action].default_duration_sec))
        except (TypeError, ValueError):
            dur = VLM_ACTION_MAP[action].default_duration_sec

        obs_txt = str(parsed.get("observation", "")).strip()[:140]
        if not obs_txt or "화면에 보이는 장면" in obs_txt or "묘사한 한국어" in obs_txt:
            obs_txt = "주변 지형과 블록들을 살피고 있다."
        thought_txt = str(parsed.get("thought", "")).strip()[:220]
        if not thought_txt or "행동을 고른 이유" in thought_txt:
            thought_txt = "앞으로 나아가며 주변을 직접 실험해 보자."
        mem_txt = str(parsed.get("new_memory", "")).strip()[:160]
        if "새로 깨달은" in mem_txt or "빈 문자열" in mem_txt:
            mem_txt = ""

        return VLMDecision(
            observation=obs_txt,
            thought=thought_txt,
            goal=str(parsed.get("goal", "주변 탐색")).strip()[:30] or "주변 탐색",
            action=action,
            duration_sec=dur,
            new_memory=mem_txt,
            latency_sec=latency,
            raw_text=raw_content,
        )

    def sleep_reflect(self, journal: SelfLearningMemoryJournal) -> List[str]:
        """Offline Sleep Consolidation: compress & refine accumulated memories to prevent forgetting."""
        if len(journal.long_term_rules) <= 6:
            journal.sleep_cycles += 1
            return journal.long_term_rules

        prompt = (
            "너는 방금 수면 단계에 들어갔다. 아래는 네가 이 낯선 3D 블록 세계에서 직접 실험해 기록한 기억들이다.\n"
            "중복되거나 덜 중요한 내용은 합치고, 생존·채굴·탐험·위험 회피에 가장 중요한 핵심 법칙 8~12개만 간결한 한국어 문장 리스트로 정리해라.\n\n"
            + "\n".join(f"- {r}" for r in journal.long_term_rules)
            + '\n\n반드시 {"rules": ["법칙1", "법칙2", ...]} 형식의 JSON으로만 응답해라.'
        )
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "options": {"temperature": 0.2, "num_predict": 400},
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            resp = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=self.timeout_sec)
            resp.raise_for_status()
            parsed = self._parse_json_safe(resp.json().get("message", {}).get("content", ""))
            rules = [str(r).strip() for r in parsed.get("rules", []) if len(str(r).strip()) >= 5]
            if rules:
                journal.long_term_rules = rules[: journal.max_long_term]
        except Exception as exc:
            print(f"  [SLEEP REFLECT WARNING] {exc}", flush=True)

        journal.sleep_cycles += 1
        journal.save()
        return journal.long_term_rules
