from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ollendius_jarvis.tools import (
    ToolContext,
    ToolExecutionError,
    ToolRegistry,
    _configured_spotify_playlist_uri,
    _known_spotify_track,
    _normalize_app_name,
    _playlist_alias_key,
    _spotify_playlist_uri_from_text,
    _split_track_artist,
    _spotify_filtered_search_uri,
    _spotify_track_uri_from_text,
    _spotify_track_score,
)


class ToolsTests(unittest.TestCase):
    def test_file_tools_are_confined_to_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ToolContext(workspace=Path(tmp), auto_confirm=True)
            tools = ToolRegistry(ctx)
            tools.run_for_cli("write_file", path="hello.txt", content="hi")
            result = tools.run_for_cli("read_file", path="hello.txt")
            self.assertEqual(result["output"], "hi")
            with self.assertRaises(ToolExecutionError):
                tools.run_for_cli("read_file", path="../outside.txt")

    def test_shell_runs_in_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ToolContext(workspace=Path(tmp), auto_confirm=True)
            tools = ToolRegistry(ctx)
            result = tools.run_for_cli("run_shell", command="pwd")
            self.assertEqual(result["exit_code"], 0)
            self.assertIn(tmp, result["output"])

    def test_shell_accepts_string_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ToolContext(workspace=Path(tmp), auto_confirm=True)
            tools = ToolRegistry(ctx)
            result = tools.run_for_cli("run_shell", command="printf ok", timeout="5")
            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(result["output"], "ok")

    def test_split_track_artist(self) -> None:
        self.assertEqual(
            _split_track_artist("play Sky by Playboi Carti on Spotify"),
            ("Sky", "Playboi Carti"),
        )
        self.assertEqual(_split_track_artist("Playboi Carti - Sky"), ("Sky", "Playboi Carti"))

    def test_spotify_track_score_prefers_exact_artist(self) -> None:
        sky = {
            "name": "Sky",
            "artists": [{"name": "Playboi Carti"}],
            "popularity": 88,
        }
        other = {
            "name": "Sky",
            "artists": [{"name": "Other Artist"}],
            "popularity": 100,
        }
        self.assertGreater(
            _spotify_track_score(sky, "Sky", "Playboi Carti"),
            _spotify_track_score(other, "Sky", "Playboi Carti"),
        )

    def test_known_spotify_track_for_sky(self) -> None:
        track = _known_spotify_track("play Sky by Playboi Carti on Spotify")
        self.assertIsNotNone(track)
        self.assertEqual(track["uri"], "spotify:track:29TPjc8wxfz4XMn21O7VsZ")
        mangled = _known_spotify_track("sky by playboy card")
        self.assertIsNotNone(mangled)
        self.assertEqual(mangled["uri"], "spotify:track:29TPjc8wxfz4XMn21O7VsZ")

    def test_spotify_track_uri_from_text(self) -> None:
        self.assertEqual(
            _spotify_track_uri_from_text("https://open.spotify.com/track/29TPjc8wxfz4XMn21O7VsZ"),
            "spotify:track:29TPjc8wxfz4XMn21O7VsZ",
        )
        self.assertEqual(
            _spotify_track_uri_from_text("spotify:track:29TPjc8wxfz4XMn21O7VsZ"),
            "spotify:track:29TPjc8wxfz4XMn21O7VsZ",
        )

    def test_spotify_filtered_search_uri_uses_track_artist(self) -> None:
        self.assertIn(
            "track%3ASky%20artist%3APlayboi%20Carti",
            _spotify_filtered_search_uri("Sky by Playboi Carti"),
        )

    def test_spotify_playlist_uri_from_text(self) -> None:
        self.assertEqual(
            _spotify_playlist_uri_from_text("https://open.spotify.com/playlist/abc123?si=test"),
            "spotify:playlist:abc123",
        )
        self.assertEqual(
            _spotify_playlist_uri_from_text("spotify:playlist:abc123"),
            "spotify:playlist:abc123",
        )

    def test_configured_spotify_playlist_alias_normalizes_names(self) -> None:
        ctx = ToolContext(
            workspace=Path.cwd(),
            settings={
                "spotify": {
                    "playlists": {
                        "my_asuka_mix": "https://open.spotify.com/playlist/abc123",
                    }
                }
            },
        )
        self.assertEqual(
            _configured_spotify_playlist_uri(ctx, "My Asuka Mix"),
            "spotify:playlist:abc123",
        )

    def test_playlist_alias_key(self) -> None:
        self.assertEqual(_playlist_alias_key("My Asuka Mix!"), "my_asuka_mix")

    def test_normalize_app_name_handles_spoken_spotify(self) -> None:
        self.assertEqual(_normalize_app_name("spot a fi"), "Spotify")
        self.assertEqual(_normalize_app_name("spot a fireplace"), "Spotify")


if __name__ == "__main__":
    unittest.main()
