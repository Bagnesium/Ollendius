from __future__ import annotations

import unittest
from pathlib import Path

from ollendius_jarvis.agent import (
    JarvisAgent,
    _clean_fast_action_text,
    _extract_playlist_request,
    _extract_spoken_spotify_query,
    _should_offer_tools,
)
from ollendius_jarvis.cli import strip_wake_word
from ollendius_jarvis.config import JarvisConfig


class FakeStreamingClient:
    def list_models(self) -> list[str]:
        return ["llama3.2"]

    def chat(self, *_args, **kwargs):
        self.last_kwargs = kwargs
        if kwargs.get("stream"):
            return iter(
                [
                    {"message": {"content": "Hello"}},
                    {"message": {"content": " world"}, "done": True},
                ]
            )
        return {"message": {"content": "Hello world"}}


class EmptyTools:
    schemas: list[dict] = []


class AgentTests(unittest.TestCase):
    def test_extracts_quoted_playlist_request(self) -> None:
        request = _extract_playlist_request(
            'yo ollendius, play the playlist titled "Asuka" on spotify, '
            "i want the song you like most, i want it random, not in order"
        )
        self.assertEqual(
            request,
            {
                "playlist_name": "Asuka",
                "shuffle": True,
                "random_track": True,
            },
        )

    def test_extracts_unquoted_playlist_request(self) -> None:
        request = _extract_playlist_request("shuffle playlist My Asuka Mix on Spotify")
        self.assertEqual(request["playlist_name"], "My Asuka Mix")
        self.assertTrue(request["shuffle"])

    def test_playlist_request_can_disable_shuffle(self) -> None:
        request = _extract_playlist_request("play playlist Focus in order on spotify")
        self.assertEqual(request["playlist_name"], "Focus")
        self.assertFalse(request["shuffle"])
        self.assertFalse(request["random_track"])

    def test_strip_wake_word_handles_greeting(self) -> None:
        self.assertEqual(
            strip_wake_word("hey jarvis open spot a fi", "jarvis"),
            "open Spotify",
        )

    def test_clean_fast_action_handles_spoken_spotify(self) -> None:
        self.assertEqual(
            _clean_fast_action_text("hey jarvis open spot a fi"),
            "open Spotify",
        )

    def test_strip_wake_word_handles_mangled_spotify_song(self) -> None:
        self.assertEqual(
            strip_wake_word(
                "hey jarvis can you open spot a fireplace sky by play with hurry",
                "jarvis",
            ),
            "open Spotify sky by Playboi Carti",
        )

    def test_strip_wake_word_handles_whisper_punctuation(self) -> None:
        self.assertEqual(
            strip_wake_word("Jarvis, Play, Sky, by Playboi Carti.", "jarvis"),
            "Play Sky by Playboi Carti",
        )

    def test_spoken_spotify_query_from_open_spotify_song(self) -> None:
        command = _clean_fast_action_text("open Spotify sky by Playboi Carti")
        self.assertEqual(
            _extract_spoken_spotify_query(command),
            "sky by Playboi Carti",
        )

    def test_spoken_spotify_query_from_played_song_sky(self) -> None:
        command = _clean_fast_action_text("open Spotify and played the song sky")
        self.assertEqual(
            _extract_spoken_spotify_query(command),
            "Sky by Playboi Carti",
        )

    def test_model_question_is_fast_answer(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/test-config.json"),
            data={
                "workspace": ".",
                "voice": {
                    "stt_backend": "whisper",
                    "whisper_model": "mlx-community/whisper-large-v3-turbo-q4",
                },
            },
        )
        agent = JarvisAgent(config, client=None, tools=None, model="llama3.2")
        result = agent._try_fast_action("what AI model is this?", "llama3.2")
        self.assertIsNotNone(result)
        self.assertIn("llama3.2", result.reply)
        self.assertIn("Whisper STT", result.reply)

    def test_hear_me_question_is_fast_answer(self) -> None:
        config = JarvisConfig(path=Path("/tmp/test-config.json"), data={"workspace": ".", "voice": {}})
        agent = JarvisAgent(config, client=None, tools=None, model="llama3.2")
        result = agent._try_fast_action("hear me? Answer yes if yes", "llama3.2")
        self.assertIsNotNone(result)
        self.assertEqual(result.reply, "yes")

    def test_tool_gating_avoids_plain_chat_actions(self) -> None:
        self.assertFalse(_should_offer_tools("Өзіңді бір қысқа сөйлеммен таныстыр."))
        self.assertTrue(_should_offer_tools("open Spotify and play Sky"))

    def test_spoken_kazakh_prompt_is_added(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/test-config.json"),
            data={
                "workspace": ".",
                "voice": {
                    "_spoken_reply": True,
                    "reply_language": "kk",
                },
            },
        )
        agent = JarvisAgent(config, client=None, tools=None, model="llama3.2")
        prompt = agent._system_prompt()
        self.assertIn("Kazakh Cyrillic", prompt)
        self.assertIn("script labels like Cyrillic", prompt)
        self.assertEqual(agent._chat_options()["num_ctx"], 4096)
        self.assertEqual(agent._chat_options()["num_predict"], 96)

    def test_spoken_fast_reply_uses_kazakh(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/test-config.json"),
            data={
                "workspace": ".",
                "voice": {
                    "_spoken_reply": True,
                    "reply_language": "kk",
                    "stt_backend": "whisper",
                    "whisper_model": "mlx-community/whisper-large-v3-turbo-q4",
                },
            },
        )
        agent = JarvisAgent(config, client=None, tools=None, model="llama3.2")
        result = agent._try_fast_action("what AI model is this?", "llama3.2")
        self.assertIsNotNone(result)
        self.assertIn("LLM моделі", result.reply)
        self.assertIn("llama3.2", result.reply)

    def test_ask_stream_emits_tokens_and_remembers_reply(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/test-config.json"),
            data={"workspace": ".", "voice": {}, "agent": {"fast_actions": False}},
        )
        client = FakeStreamingClient()
        agent = JarvisAgent(config, client=client, tools=EmptyTools(), model="llama3.2")
        starts: list[str] = []
        tokens: list[str] = []
        ended = []

        result, streamed = agent.ask_stream(
            "say hello",
            on_start=starts.append,
            on_token=tokens.append,
            on_end=lambda: ended.append(True),
        )

        self.assertTrue(streamed)
        self.assertEqual(starts, ["llama3.2"])
        self.assertEqual(tokens, ["Hello", " world"])
        self.assertEqual(result.reply, "Hello world")
        self.assertEqual(agent.history[-1]["content"], "Hello world")
        self.assertTrue(ended)


if __name__ == "__main__":
    unittest.main()
