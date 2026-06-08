from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .config import JarvisConfig
from .model_router import choose_model, extract_model_selector
from .ollama_client import OllamaClient, OllamaError
from .tools import ToolExecutionError, ToolRegistry
from .voice import infer_tts_language, spoken_language_name


SYSTEM_PROMPT = """You are Ollendius, a local open-source voice/action assistant.
You run on the user's machine through Ollama and local tools.
Keep replies concise and useful.
Use tools when the user wants desktop actions, Spotify, file inspection, file edits, builds, tests, or shell automation.
For coding tasks, inspect relevant files before changing them when possible.
Never claim you ran a tool unless a tool result says it succeeded.
Destructive shell commands and file writes may require user confirmation.
The active workspace is: {workspace}
"""


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    ok: bool
    output: str


@dataclass
class ConversationResult:
    reply: str
    model: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


class JarvisAgent:
    def __init__(
        self,
        config: JarvisConfig,
        client: OllamaClient,
        tools: ToolRegistry,
        *,
        model: str | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.tools = tools
        self.model_override = model
        self.history: list[dict[str, Any]] = []
        self._available_models: list[str] | None = None

    def refresh_models(self) -> list[str]:
        self._available_models = self.client.list_models()
        return self._available_models

    def _models(self) -> list[str]:
        if self._available_models is None:
            try:
                self._available_models = self.client.list_models()
            except OllamaError:
                self._available_models = []
        return self._available_models

    def reset(self) -> None:
        self.history.clear()

    def ask(self, user_text: str) -> ConversationResult:
        explicit_model, cleaned_text = extract_model_selector(user_text)
        model = choose_model(
            cleaned_text,
            self.config,
            self._models(),
            explicit_model=explicit_model or self.model_override,
        )

        if self.config.agent.get("fast_actions", True):
            fast_result = self._try_fast_action(cleaned_text, model)
            if fast_result:
                return fast_result

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt()}
        ]
        messages.extend(self.history)
        messages.append({"role": "user", "content": cleaned_text})

        tool_records: list[ToolCallRecord] = []
        max_rounds = int(self.config.agent.get("max_tool_rounds", 5))
        last_content = ""
        options = self._chat_options()
        spoken_mode = bool(self._spoken_reply_language())
        tool_schemas = self.tools.schemas if self.tools and _should_offer_tools(cleaned_text) else []

        for _ in range(max_rounds):
            response = self.client.chat(
                model,
                messages,
                tools=tool_schemas,
                stream=False,
                options=options,
                think=False if spoken_mode else None,
            )
            message = response.get("message", {}) if isinstance(response, dict) else {}
            last_content = str(message.get("content") or "").strip()
            tool_calls = message.get("tool_calls") or []

            if not tool_calls:
                self._remember(cleaned_text, last_content)
                return ConversationResult(reply=last_content or "(no response)", model=model, tool_calls=tool_records)

            messages.append(
                {
                    "role": "assistant",
                    "content": last_content,
                    "tool_calls": tool_calls,
                }
            )

            for call in tool_calls:
                name, arguments = _normalize_tool_call(call)
                try:
                    result = self.tools.run(name, arguments)
                    ok = bool(result.get("ok", False))
                    output = str(result.get("output", result))
                except Exception as exc:  # Keep tool failures visible to the model.
                    ok = False
                    output = f"{type(exc).__name__}: {exc}"
                    result = {"ok": False, "output": output}

                tool_records.append(
                    ToolCallRecord(name=name, arguments=arguments, ok=ok, output=output)
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=True),
                    }
                )

        summary = last_content or "I hit the tool-call limit before producing a final response."
        if tool_records:
            summary += "\n\nTool work completed; ask me to continue if you want the next step."
        self._remember(cleaned_text, summary)
        return ConversationResult(reply=summary, model=model, tool_calls=tool_records)

    def ask_stream(
        self,
        user_text: str,
        *,
        on_start: Callable[[str], None],
        on_token: Callable[[str], None],
        on_end: Callable[[], None],
    ) -> tuple[ConversationResult, bool]:
        explicit_model, cleaned_text = extract_model_selector(user_text)
        model = choose_model(
            cleaned_text,
            self.config,
            self._models(),
            explicit_model=explicit_model or self.model_override,
        )

        if self.config.agent.get("fast_actions", True):
            fast_result = self._try_fast_action(cleaned_text, model)
            if fast_result:
                return fast_result, False

        tool_schemas = self.tools.schemas if self.tools and _should_offer_tools(cleaned_text) else []
        if tool_schemas:
            return self.ask(user_text), False

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt()}
        ]
        messages.extend(self.history)
        messages.append({"role": "user", "content": cleaned_text})

        options = self._chat_options()
        spoken_mode = bool(self._spoken_reply_language())
        reply_parts: list[str] = []

        on_start(model)
        try:
            events = self.client.chat(
                model,
                messages,
                stream=True,
                options=options,
                think=False if spoken_mode else None,
            )
            for event in events:
                message = event.get("message", {}) if isinstance(event, dict) else {}
                content = str(message.get("content") or "")
                if content:
                    reply_parts.append(content)
                    on_token(content)
                if isinstance(event, dict) and event.get("done"):
                    break
        finally:
            on_end()

        reply = "".join(reply_parts).strip() or "(no response)"
        self._remember(cleaned_text, reply)
        return ConversationResult(reply=reply, model=model), True

    def _system_prompt(self) -> str:
        prompt = SYSTEM_PROMPT.format(workspace=self.config.workspace)
        language = self._spoken_reply_language()
        if language:
            prompt += "\n" + _spoken_reply_instruction(language)
        return prompt

    def _remember(self, user_text: str, assistant_text: str) -> None:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})
        if len(self.history) > 24:
            self.history = self.history[-24:]

    def _try_fast_action(self, user_text: str, model: str) -> ConversationResult | None:
        text = _clean_fast_action_text(user_text)
        lowered = text.lower()

        if re.search(r"\b(can you hear me|do you hear me|are you listening)\b", lowered) or re.match(
            r"hear me\b", lowered
        ):
            return ConversationResult(reply=self._localized_fast_reply("hear_yes"), model=model)

        if re.search(r"\b(what|which)\s+(ai\s+)?model\b", lowered) or re.search(
            r"\bmodel are you using\b", lowered
        ):
            voice = self.config.voice
            stt = str(voice.get("stt_backend") or "whisper")
            whisper_model = str(voice.get("whisper_model") or "mlx-community/whisper-large-v3-turbo-q4")
            if stt == "whisper":
                detail = self._localized_fast_reply(
                    "model_whisper",
                    model=model,
                    whisper_model=whisper_model,
                )
            else:
                detail = self._localized_fast_reply("model_stt", model=model, stt=stt)
            return ConversationResult(reply=detail, model=model)

        if re.fullmatch(
            r"(what'?s playing|what song is this|current (song|track))( on spotify| spotify)?",
            lowered,
        ):
            result = self._run_fast_tool("spotify_current_track", {})
            return ConversationResult(reply=result, model=model)

        shuffle_match = re.fullmatch(
            r"(?:turn\s+)?(?:spotify\s+)?shuffle\s+(on|off|up|down|true|false)",
            lowered,
        )
        if shuffle_match:
            enabled = shuffle_match.group(1) in {"on", "up", "true"}
            result = self._run_fast_tool("spotify_shuffle", {"enabled": enabled})
            return ConversationResult(reply=result, model=model)

        volume_match = re.search(
            r"(?:set\s+)?(?:spotify\s+)?volume(?:\s+to)?\s+([0-9]{1,3})",
            lowered,
        )
        if volume_match and ("spotify" in lowered or "volume" in lowered):
            result = self._run_fast_tool("spotify_volume", {"level": int(volume_match.group(1))})
            return ConversationResult(reply=result, model=model)

        if re.fullmatch(r"(pause|resume|next|previous|skip|playpause)( spotify| music)?", lowered):
            action = lowered.split()[0]
            if action == "skip":
                action = "next"
            if action == "resume":
                action = "play"
            result = self._run_fast_tool("spotify_control", {"action": action})
            return ConversationResult(reply=result, model=model)

        playlist = _extract_playlist_request(text)
        if playlist:
            result = self._run_fast_tool(
                "spotify_play_playlist",
                {
                    "playlist_name": playlist["playlist_name"],
                    "shuffle": playlist["shuffle"],
                    "random_track": playlist["random_track"],
                },
            )
            return ConversationResult(reply=result, model=model)

        spoken_spotify_query = _extract_spoken_spotify_query(text)
        if spoken_spotify_query:
            result = self._run_fast_tool("spotify_play", {"query": spoken_spotify_query})
            return ConversationResult(reply=result, model=model)

        play_match = re.search(
            r"(?:^|\b)(?:play|put on)\s+(.+?)(?:\s+(?:on|in)\s+spotify)?$",
            text,
            flags=re.IGNORECASE,
        )
        if play_match and ("spotify" in lowered or lowered.startswith(("play ", "put on "))):
            query = play_match.group(1).strip()
            query = re.sub(r"\s+(?:on|in)\s+spotify$", "", query, flags=re.IGNORECASE).strip()
            result = self._run_fast_tool("spotify_play", {"query": query})
            return ConversationResult(reply=result, model=model)

        open_match = re.fullmatch(r"open\s+([A-Za-z0-9 ._\-]+)", text, flags=re.IGNORECASE)
        if open_match:
            app_name = open_match.group(1).strip()
            result = self._run_fast_tool("open_app", {"app_name": app_name})
            return ConversationResult(reply=result, model=model)

        return None

    def _run_fast_tool(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            result = self.tools.run(name, arguments)
            return str(result.get("output", result))
        except (ToolExecutionError, OSError, ValueError) as exc:
            return f"{name} failed: {exc}"

    def _spoken_reply_language(self) -> str | None:
        voice = self.config.voice
        if not voice.get("_spoken_reply") and not voice.get("_reply_language_override"):
            return None
        return infer_tts_language(voice)

    def _chat_options(self) -> dict[str, Any] | None:
        if not self._spoken_reply_language():
            return None
        return {
            "num_ctx": int(self.config.agent.get("spoken_num_ctx", 4096)),
            "num_predict": int(self.config.agent.get("spoken_max_tokens", 96)),
            "temperature": float(self.config.agent.get("spoken_temperature", 0.3)),
        }

    def _localized_fast_reply(self, key: str, **values: str) -> str:
        language = self._spoken_reply_language()
        if language == "kk":
            if key == "hear_yes":
                return "Иә, естіп тұрмын."
            if key == "model_whisper":
                return (
                    f"LLM моделі: {values['model']}. "
                    f"Дауыс үшін Whisper STT қолданылып тұр: {values['whisper_model']}."
                )
            if key == "model_stt":
                return f"LLM моделі: {values['model']}. Дауыс үшін {values['stt']} қолданылып тұр."
        if key == "hear_yes":
            return "yes"
        if key == "model_whisper":
            return f"I'm using {values['model']} for the LLM and Whisper STT ({values['whisper_model']}) for voice."
        if key == "model_stt":
            return f"I'm using {values['model']} for the LLM and {values['stt']} for voice."
        return ""


def _normalize_tool_call(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    function = call.get("function", {}) if isinstance(call, dict) else {}
    name = str(function.get("name") or call.get("name") or "")
    arguments = function.get("arguments", call.get("arguments", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            arguments = {"raw": arguments}
    if not isinstance(arguments, dict):
        arguments = {}
    if not name:
        raise ToolExecutionError(f"Malformed tool call: {call}")
    return name, arguments


def _spoken_reply_instruction(language: str) -> str:
    name = spoken_language_name(language) or language
    if language == "kk":
        return (
            "Spoken reply mode is active. Answer in natural Kazakh Cyrillic. "
            "Do not mix English or Russian into the answer unless a proper noun, app name, song title, "
            "file path, command, or code token must stay exactly as written. "
            "When describing yourself, speak in first person as Ollendius. "
            "Use clear Kazakh terms such as ашық бастапқы кодты for open-source and жергілікті for local. "
            "Keep replies short and conversational unless the user asks for detail. "
            "Do not use markdown, JSON, code fences, bullet labels, phonetic hints, transliteration, "
            "script labels like Cyrillic, or hidden reasoning tags. "
            "Write ordinary numbers as Kazakh words when practical."
        )
    return (
        f"Spoken reply mode is active. Answer in natural {name}. "
        "Keep replies short and conversational unless the user asks for detail. "
        "Do not use markdown, JSON, code fences, bullet labels, phonetic hints, transliteration, "
        "script labels, or hidden reasoning tags. "
        "Preserve app names, song titles, file paths, commands, and code tokens exactly."
    )


def _clean_fast_action_text(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    cleaned = re.sub(r"^(?:hey|yo|okay|ok)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:jarvis|ollendius)[, ]+", "", cleaned, flags=re.IGNORECASE)
    replacements = {
        r"\bspot\s+a\s+fireplace\b": "Spotify",
        r"\bspot\s+a\s+fi\b": "Spotify",
        r"\bspot\s+if\s+i(?:\s+am)?\b": "Spotify",
        r"\bspot\s+of\s+i\b": "Spotify",
        r"\bspots\s+if\s+i(?:\s+am)?\b": "Spotify",
        r"\bspotifi\b": "Spotify",
        r"\bplay\s+with\s+(?:hurry|harry)\b": "Playboi Carti",
        r"\bplayboy\s+(?:party|card|cardi|cart|carty|carti)\b": "Playboi Carti",
        r"\bplay\s+by\s+(?:card|cardi|cart|carty|carti)\b": "Playboi Carti",
    }
    for pattern, replacement in replacements.items():
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"^(play|open|pause|resume|next|previous|skip|shuffle),\s+",
        r"\1 ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\bsky,\s+by\b", "Sky by", cleaned, flags=re.IGNORECASE)
    return cleaned


def _should_offer_tools(text: str) -> bool:
    lowered = text.lower()
    action_patterns = (
        r"\b(open|launch|start|quit|close)\b",
        r"\b(play|pause|resume|next|previous|skip|shuffle|volume|spotify|song|playlist|music)\b",
        r"\b(run|shell|terminal|command|install|pull|serve)\b",
        r"\b(read|write|edit|create|delete|move|rename|file|folder|directory)\b",
        r"\b(code|build|test|fix|debug|refactor|implement|app|script|project)\b",
    )
    return any(re.search(pattern, lowered) for pattern in action_patterns)


def _extract_spoken_spotify_query(text: str) -> str | None:
    lowered = text.lower()
    if "spotify" not in lowered:
        return None
    if not re.search(r"\b(play|played|song|sky)\b", lowered):
        return None

    query = re.sub(r"^.*?\bspotify\b(?:\s+and)?", "", text, flags=re.IGNORECASE).strip()
    query = re.sub(r"^(?:can you|could you|please)\s+", "", query, flags=re.IGNORECASE).strip()
    query = re.sub(r"^(?:play|played|playing|put on)\s+", "", query, flags=re.IGNORECASE).strip()
    query = re.sub(r"^(?:the\s+)?song\s+", "", query, flags=re.IGNORECASE).strip()
    query = re.sub(r"\s+(?:on|in)\s+spotify\s*$", "", query, flags=re.IGNORECASE).strip()
    query = query.strip(" ,.;:-")

    if "sky" in lowered and (not query or query.lower() in {"the song", "song"}):
        query = "Sky by Playboi Carti"
    elif re.search(r"\bsky\b", query, flags=re.IGNORECASE) and "playboi carti" not in query.lower():
        if re.search(r"\bplayboi carti\b", text, flags=re.IGNORECASE):
            query = re.sub(r"\bsky\b.*", "Sky by Playboi Carti", query, flags=re.IGNORECASE)
        elif len(query.split()) <= 4:
            query = "Sky by Playboi Carti"

    return query or None


def _extract_playlist_request(text: str) -> dict[str, Any] | None:
    lowered = text.lower()
    if "playlist" not in lowered and "spotify:playlist:" not in lowered and "open.spotify.com/playlist/" not in lowered:
        return None

    direct = re.search(
        r"(spotify:playlist:[A-Za-z0-9]+|https?://open\.spotify\.com/(?:user/[^/]+/)?playlist/[A-Za-z0-9][^ ]*)",
        text,
        flags=re.IGNORECASE,
    )
    if direct:
        playlist_name = direct.group(1).strip()
    else:
        quoted = re.search(
            r"playlist\s+(?:titled|called|named)?\s*[\"']([^\"']+)[\"']",
            text,
            flags=re.IGNORECASE,
        )
        if quoted:
            playlist_name = quoted.group(1).strip()
        else:
            match = re.search(
                r"(?:play|put on|shuffle|start)?\s*(?:the\s+)?playlist\s+"
                r"(?:(?:titled|called|named)\s+)?(.+)",
                text,
                flags=re.IGNORECASE,
            )
            if not match:
                return None
            playlist_name = match.group(1).strip()
            playlist_name = re.split(
                r"\s+(?:on|in)\s+spotify\b|,|\s+i\s+want\b|\s+and\s+i\s+want\b",
                playlist_name,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            playlist_name = re.sub(
                r"\s+\b(?:in order|no shuffle|shuffle off|not random|random|shuffle|shuffled)\b.*$",
                "",
                playlist_name,
                flags=re.IGNORECASE,
            ).strip()
            playlist_name = playlist_name.strip("\"' ")

    if not playlist_name or playlist_name.lower() in {"the", "a", "my"}:
        return None

    no_shuffle = bool(re.search(r"\b(no shuffle|shuffle off|not random)\b", lowered))
    no_shuffle = no_shuffle or bool(re.search(r"\bin order\b", lowered) and "not in order" not in lowered)
    wants_random = bool(re.search(r"\b(random|shuffle|shuffled|not in order|surprise)\b", lowered))
    shuffle = False if no_shuffle else True
    return {
        "playlist_name": playlist_name,
        "shuffle": shuffle,
        "random_track": shuffle or wants_random,
    }
