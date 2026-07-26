from __future__ import annotations

import json
import os
import platform
import random
import re
import shlex
import ssl
import subprocess
import time
from base64 import b64encode
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .safety import is_dangerous_shell, truncate


KNOWN_SPOTIFY_TRACKS: dict[str, dict[str, Any]] = {
    "sky": {
        "uri": "spotify:track:29TPjc8wxfz4XMn21O7VsZ",
        "name": "Sky",
        "artists": ["Playboi Carti"],
        "album": "Whole Lotta Red",
        "source": "local-known-track",
    },
    "sky playboi carti": {
        "uri": "spotify:track:29TPjc8wxfz4XMn21O7VsZ",
        "name": "Sky",
        "artists": ["Playboi Carti"],
        "album": "Whole Lotta Red",
        "source": "local-known-track",
    },
    "playboi carti sky": {
        "uri": "spotify:track:29TPjc8wxfz4XMn21O7VsZ",
        "name": "Sky",
        "artists": ["Playboi Carti"],
        "album": "Whole Lotta Red",
        "source": "local-known-track",
    },
}

APP_ALIASES: dict[str, str] = {
    "spot a fi": "Spotify",
    "spot a fireplace": "Spotify",
    "spot if i": "Spotify",
    "spot if i am": "Spotify",
    "spot of i": "Spotify",
    "spots if i": "Spotify",
    "spots if i am": "Spotify",
    "spelled a fireplace": "Spotify",
    "spotifi": "Spotify",
    "spotify": "Spotify",
    "visual studio code": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "v s code": "Visual Studio Code",
    "cursor": "Cursor",
}

SPOTIFY_USER_SCOPES = (
    "playlist-read-private "
    "playlist-read-collaborative "
    "user-read-currently-playing "
    "user-read-playback-state "
    "user-modify-playback-state"
)


class ToolExecutionError(RuntimeError):
    """Raised when a tool cannot run safely."""


ConfirmCallback = Callable[[str], bool]


def default_confirm(prompt: str) -> bool:
    try:
        answer = input(f"{prompt} [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


@dataclass
class ToolContext:
    workspace: Path
    auto_confirm: bool = False
    allow_unsafe: bool = False
    confirm: ConfirmCallback = default_confirm
    settings: dict[str, Any] = field(default_factory=dict)
    settings_path: Path | None = None

    def require_confirmation(self, summary: str) -> None:
        if self.auto_confirm:
            return
        if not self.confirm(summary):
            raise ToolExecutionError("User declined tool execution.")

    @property
    def workspace_root(self) -> Path:
        return self.workspace.expanduser().resolve()

    def save_settings(self) -> None:
        if not self.settings_path:
            return
        self.settings_path.expanduser().parent.mkdir(parents=True, exist_ok=True)
        with self.settings_path.expanduser().open("w", encoding="utf-8") as file:
            json.dump(self.settings, file, indent=2, sort_keys=True)
            file.write("\n")


def _success(output: str, **extra: Any) -> dict[str, Any]:
    return {"ok": True, "output": output, **extra}


def _resolve_workspace_path(workspace: Path, path: str) -> Path:
    root = workspace.expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise ToolExecutionError(f"Path is outside the workspace: {path}")
    return resolved


def _run_process(args: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, text=True, capture_output=True, timeout=timeout, check=False)


def _run_applescript(script: str, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return _run_process(["osascript", "-e", script, "--", *args], timeout=timeout)


def open_app(ctx: ToolContext, app_name: str) -> dict[str, Any]:
    app_name = _normalize_app_name(app_name)
    system = platform.system()
    if system == "Darwin":
        completed = _run_process(["open", "-a", app_name])
    elif system == "Windows":
        completed = subprocess.run(
            ["cmd", "/c", "start", "", app_name],
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
    else:
        completed = _run_process([shutil_which_or("gtk-launch", "xdg-open"), app_name])
    if completed.returncode != 0:
        raise ToolExecutionError(completed.stderr.strip() or f"Could not open {app_name}.")
    return _success(f"Opened {app_name}.")


def _normalize_app_name(app_name: str) -> str:
    cleaned = " ".join(app_name.strip().split())
    key = _normalize_music_text(cleaned)
    return APP_ALIASES.get(key, cleaned)


def open_url(ctx: ToolContext, url: str) -> dict[str, Any]:
    system = platform.system()
    if system == "Darwin":
        args = ["open", url]
    elif system == "Windows":
        args = ["cmd", "/c", "start", "", url]
    else:
        args = [shutil_which_or("xdg-open", "gio"), url]
    completed = _run_process(args)
    if completed.returncode != 0:
        raise ToolExecutionError(completed.stderr.strip() or f"Could not open {url}.")
    return _success(f"Opened {url}.")


def web_search(ctx: ToolContext, query: str) -> dict[str, Any]:
    if not query.strip():
        raise ToolExecutionError("A search query is required.")
    encoded_query = quote(query.strip())
    search_url = f"https://www.google.com/search?q={encoded_query}"
    return open_url(ctx, search_url)


def spotify_play(ctx: ToolContext, query: str) -> dict[str, Any]:
    if not query.strip():
        raise ToolExecutionError("A Spotify search query is required.")
    clean_query = _normalize_music_query_aliases(query.strip())
    spotify_uri = _spotify_track_uri_from_text(clean_query)
    encoded = quote(clean_query)
    search_uri = clean_query if clean_query.startswith("spotify:search:") else f"spotify:search:{encoded}"

    system = platform.system()
    if system == "Darwin":
        if spotify_uri:
            result = _spotify_play_track_uri_macos(spotify_uri)
            return _success(result, query=clean_query)

        track = _known_spotify_track(clean_query) or _spotify_resolve_track(ctx, clean_query)
        if track:
            result = _spotify_play_track_uri_macos(track["uri"])
            return _success(result, query=clean_query, resolved_track=track)

        result = _spotify_open_search_macos(clean_query, _spotify_filtered_search_uri(clean_query))
        if result:
            return _success(result, query=clean_query)
    elif system == "Windows":
        subprocess.run(["cmd", "/c", "start", "", spotify_uri or search_uri], check=False)
    else:
        _run_process([shutil_which_or("xdg-open", "gio"), spotify_uri or search_uri])
    return _success(f"Opened Spotify search for: {clean_query}", query=clean_query)


def spotify_play_playlist(
    ctx: ToolContext,
    playlist_name: str,
    shuffle: bool = True,
    random_track: bool = True,
) -> dict[str, Any]:
    clean_name = playlist_name.strip()
    if not clean_name:
        raise ToolExecutionError("A Spotify playlist name or URI is required.")

    playlist_uri = _spotify_playlist_uri_from_text(clean_name) or _configured_spotify_playlist_uri(ctx, clean_name)
    token = _spotify_any_api_token(ctx)
    resolved_playlist: dict[str, Any] | None = None
    if not playlist_uri and token:
        resolved_playlist = _spotify_resolve_playlist(ctx, clean_name, token)
        if resolved_playlist:
            playlist_uri = str(resolved_playlist.get("uri") or "")

    display_name = str((resolved_playlist or {}).get("name") or clean_name)
    system = platform.system()
    if system == "Darwin":
        if playlist_uri and random_track and token:
            track = _spotify_random_track_from_playlist(playlist_uri, token)
            if track:
                result = _spotify_play_track_uri_macos(str(track["uri"]))
                return _success(
                    f"{result} from playlist {display_name} (random pick).",
                    playlist=display_name,
                    playlist_uri=playlist_uri,
                    track=track,
                )

        if playlist_uri:
            result = _spotify_open_playlist_uri_macos(playlist_uri, shuffle=bool(shuffle))
            return _success(result, playlist=display_name, playlist_uri=playlist_uri)

        result = _spotify_open_playlist_search_macos(clean_name, shuffle=bool(shuffle))
        return _success(result, playlist=clean_name)

    playlist_target = playlist_uri or _spotify_playlist_search_uri(clean_name)
    if system == "Windows":
        subprocess.run(["cmd", "/c", "start", "", playlist_target], check=False)
    else:
        _run_process([shutil_which_or("xdg-open", "gio"), playlist_target])
    return _success(f"Opened Spotify playlist: {display_name}", playlist=display_name, playlist_uri=playlist_uri)


def _spotify_track_uri_from_text(text: str) -> str | None:
    if text.startswith("spotify:track:"):
        return text
    match = re.search(r"open\.spotify\.com/track/([A-Za-z0-9]+)", text)
    if match:
        return f"spotify:track:{match.group(1)}"
    return None


def _spotify_playlist_uri_from_text(text: str) -> str | None:
    if text.startswith("spotify:playlist:"):
        return text
    match = re.search(r"open\.spotify\.com/(?:user/[^/]+/)?playlist/([A-Za-z0-9]+)", text)
    if match:
        return f"spotify:playlist:{match.group(1)}"
    return None


def _spotify_playlist_id_from_uri(playlist_uri: str) -> str | None:
    match = re.match(r"spotify:playlist:([A-Za-z0-9]+)$", playlist_uri)
    return match.group(1) if match else None


def _configured_spotify_playlist_uri(ctx: ToolContext, playlist_name: str) -> str | None:
    spotify = _spotify_settings(ctx)
    playlists = spotify.get("playlists") or {}
    if not isinstance(playlists, dict):
        return None

    wanted = _playlist_alias_key(playlist_name)
    for key, value in playlists.items():
        if not value:
            continue
        key_text = str(key)
        if key_text == playlist_name or _playlist_alias_key(key_text) == wanted:
            return _spotify_playlist_uri_from_text(str(value)) or str(value)
    return None


def _known_spotify_track(query: str) -> dict[str, Any] | None:
    query = _normalize_music_query_aliases(query)
    track_name, artist_name = _split_track_artist(query)
    candidates = [
        query,
        f"{track_name or ''} {artist_name or ''}",
        f"{artist_name or ''} {track_name or ''}",
    ]
    for candidate in candidates:
        key = _normalize_music_text(candidate)
        if key in KNOWN_SPOTIFY_TRACKS:
            return dict(KNOWN_SPOTIFY_TRACKS[key])
    return None


def _spotify_filtered_search_uri(query: str) -> str:
    track_name, artist_name = _split_track_artist(query)
    if track_name and artist_name:
        search = f'track:{track_name} artist:{artist_name}'
    else:
        search = query
    return f"spotify:search:{quote(search)}"


def _spotify_playlist_search_uri(playlist_name: str) -> str:
    return f"spotify:search:{quote(playlist_name)}"


def _spotify_play_track_uri_macos(track_uri: str) -> str:
    completed = _run_applescript(
        'on run argv\n'
        '  tell application "Spotify"\n'
        "    activate\n"
        "    play track (item 1 of argv)\n"
        "    delay 0.5\n"
        '    return "Playing " & name of current track & " by " & artist of current track\n'
        "  end tell\n"
        "end run",
        track_uri,
    )
    if completed.returncode == 0:
        return completed.stdout.strip()
    raise ToolExecutionError(completed.stderr.strip() or "Spotify could not play that track URI.")


def _spotify_open_playlist_uri_macos(playlist_uri: str, *, shuffle: bool = True) -> str:
    script = r'''
on run argv
  set playlistUri to item 1 of argv
  set shouldShuffle to item 2 of argv

  do shell script "open " & quoted form of playlistUri
  delay 1.4

  tell application "Spotify"
    activate
    if shouldShuffle is "true" then set shuffling to true
    play
    delay 0.8
    try
      if player state is playing then
        return "Opened Spotify playlist and set shuffle " & shouldShuffle & ". Spotify currently reports: " & name of current track & " by " & artist of current track
      end if
    end try
  end tell

  return "Opened Spotify playlist and set shuffle " & shouldShuffle & ". Press Play in Spotify if it did not start."
end run
'''
    completed = _run_applescript(script, playlist_uri, "true" if shuffle else "false", timeout=30.0)
    if completed.returncode == 0:
        return completed.stdout.strip()
    _run_process(["open", playlist_uri])
    stderr = completed.stderr.strip()
    if stderr:
        return f"Opened Spotify playlist, but playback automation failed: {stderr}"
    return "Opened Spotify playlist, but playback automation failed."


def _spotify_open_search_macos(query: str, search_uri: str) -> str:
    _run_process(["open", search_uri])
    _run_process(["osascript", "-e", 'tell application "Spotify" to activate'])
    return (
        f"Opened Spotify search for: {query}. I did not autoplay because I could not resolve "
        "an exact track URI. Add Spotify API credentials for exact matching."
    )


def _spotify_open_playlist_search_macos(playlist_name: str, *, shuffle: bool = True) -> str:
    search_uri = _spotify_playlist_search_uri(playlist_name)
    completed = _run_applescript(
        r'''
on run argv
  set searchUri to item 1 of argv
  set shouldShuffle to item 2 of argv

  do shell script "open " & quoted form of searchUri
  delay 1.0
  tell application "Spotify"
    activate
    if shouldShuffle is "true" then set shuffling to true
  end tell
end run
''',
        search_uri,
        "true" if shuffle else "false",
        timeout=10.0,
    )
    if completed.returncode != 0:
        _run_process(["open", search_uri])
    return (
        f"Opened Spotify search for playlist: {playlist_name}. I turned shuffle "
        f"{'on' if shuffle else 'off'}, but I need either Spotify login or a saved playlist URI "
        "to pick and autoplay an exact playlist track."
    )


def _spotify_play_top_result_macos(
    query: str,
    search_uri: str,
    *,
    search_text: str | None = None,
) -> str:
    # Spotify's desktop app does not expose search via AppleScript. This uses UI scripting
    # only after opening a narrowed Spotify search URI, so we do not blindly play a broad
    # top result for the user's original text.
    script = r'''
on run argv
  set displayText to item 1 of argv
  set searchUri to item 2 of argv

  do shell script "open " & quoted form of searchUri
  delay 1.4

  tell application "Spotify" to activate
  delay 0.4
  tell application "System Events"
    if not (exists process "Spotify") then error "Spotify is not running"
    tell process "Spotify"
      set frontmost to true
      repeat 3 times
        key code 48
        delay 0.12
      end repeat
      key code 125
      delay 0.1
      key code 36
      delay 1.2
    end tell
  end tell

  tell application "Spotify"
    try
      if player state is playing then
        return "Playing " & name of current track & " by " & artist of current track
      end if
    end try
  end tell

  tell application "System Events"
    tell process "Spotify"
      set frontmost to true
      key code 36
      delay 1.0
    end tell
  end tell

  tell application "Spotify"
    try
      if player state is playing then
        return "Playing " & name of current track & " by " & artist of current track
      end if
    end try
  end tell

  return "Opened Spotify search for: " & displayText & ". I could not confirm playback from the Spotify app."
end run
'''
    completed = _run_applescript(script, query, search_uri, search_text or query, timeout=30.0)
    if completed.returncode == 0:
        return completed.stdout.strip()

    _run_process(["open", search_uri])
    stderr = completed.stderr.strip()
    if "not allowed to send keystrokes" in stderr or "not allowed assistive access" in stderr:
        return (
            "Opened Spotify search. Enable Accessibility permission for your terminal app so "
            "Ollendius can select and play the top result."
        )
    if stderr:
        return f"Opened Spotify search, but playback automation failed: {stderr}"
    return "Opened Spotify search, but playback automation failed."


def _spotify_resolve_track(ctx: ToolContext, query: str) -> dict[str, Any] | None:
    client_id, client_secret, market = _spotify_credentials(ctx)
    if not client_id or not client_secret:
        return None

    token = _spotify_client_credentials_token(client_id, client_secret)
    track_name, artist_name = _split_track_artist(query)
    search_query = (
        f'track:"{track_name}" artist:"{artist_name}"'
        if track_name and artist_name
        else query
    )
    params = {
        "q": search_query,
        "type": "track",
        "limit": "8",
        "market": market or "US",
    }
    payload = _http_json(
        f"https://api.spotify.com/v1/search?{urlencode(params)}",
        headers={"Authorization": f"Bearer {token}"},
    )
    items = (((payload or {}).get("tracks") or {}).get("items") or [])
    if not items:
        return None
    scored = sorted(
        ((item, _spotify_track_score(item, track_name or query, artist_name)) for item in items),
        key=lambda pair: pair[1],
        reverse=True,
    )
    best, score = scored[0]
    if score < 60:
        return None
    artists = [artist.get("name", "") for artist in best.get("artists", [])]
    return {
        "uri": best.get("uri"),
        "name": best.get("name"),
        "artists": artists,
        "album": (best.get("album") or {}).get("name"),
        "score": score,
    }


def _spotify_resolve_playlist(ctx: ToolContext, playlist_name: str, token: str) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    if _spotify_user_access_token(ctx, refresh=False):
        candidates.extend(_spotify_user_playlists(token))
    candidates.extend(_spotify_search_playlists(ctx, playlist_name, token))
    if not candidates:
        return None

    scored = sorted(
        ((playlist, _spotify_playlist_score(playlist, playlist_name)) for playlist in candidates),
        key=lambda pair: pair[1],
        reverse=True,
    )
    best, score = scored[0]
    if score < 45:
        return None
    return {
        "uri": best.get("uri"),
        "name": best.get("name"),
        "owner": ((best.get("owner") or {}).get("display_name") if isinstance(best.get("owner"), dict) else None),
        "score": score,
        "source": "spotify-api",
    }


def _spotify_user_playlists(token: str) -> list[dict[str, Any]]:
    playlists: list[dict[str, Any]] = []
    url = "https://api.spotify.com/v1/me/playlists?limit=50"
    for _ in range(6):
        payload = _http_json(url, headers={"Authorization": f"Bearer {token}"})
        playlists.extend((payload or {}).get("items") or [])
        url = str((payload or {}).get("next") or "")
        if not url:
            break
    return playlists


def _spotify_search_playlists(ctx: ToolContext, playlist_name: str, token: str) -> list[dict[str, Any]]:
    params = {
        "q": playlist_name,
        "type": "playlist",
        "limit": "10",
        "market": _spotify_market_from_settings(_spotify_settings(ctx)),
    }
    try:
        payload = _http_json(
            f"https://api.spotify.com/v1/search?{urlencode(params)}",
            headers={"Authorization": f"Bearer {token}"},
        )
    except ToolExecutionError:
        return []
    return (((payload or {}).get("playlists") or {}).get("items") or [])


def _spotify_random_track_from_playlist(playlist_uri: str, token: str) -> dict[str, Any] | None:
    playlist_id = _spotify_playlist_id_from_uri(playlist_uri)
    if not playlist_id:
        return None

    first_page = _http_json(
        f"https://api.spotify.com/v1/playlists/{playlist_id}/tracks?{urlencode({'limit': '1', 'fields': 'total'})}",
        headers={"Authorization": f"Bearer {token}"},
    )
    total = int((first_page or {}).get("total") or 0)
    if total <= 0:
        return None

    offset = random.randrange(total)
    params = urlencode(
        {
            "limit": "25",
            "offset": str(offset),
            "fields": "items(track(uri,name,type,artists(name),is_playable)),next,total",
        }
    )
    payload = _http_json(
        f"https://api.spotify.com/v1/playlists/{playlist_id}/tracks?{params}",
        headers={"Authorization": f"Bearer {token}"},
    )
    tracks = _spotify_track_items(payload)
    if not tracks and offset:
        payload = _http_json(
            f"https://api.spotify.com/v1/playlists/{playlist_id}/tracks?"
            f"{urlencode({'limit': '25', 'offset': '0', 'fields': 'items(track(uri,name,type,artists(name),is_playable)),next,total'})}",
            headers={"Authorization": f"Bearer {token}"},
        )
        tracks = _spotify_track_items(payload)
    if not tracks:
        return None
    track = random.choice(tracks)
    return {
        "uri": track.get("uri"),
        "name": track.get("name"),
        "artists": [artist.get("name", "") for artist in track.get("artists", []) if isinstance(artist, dict)],
    }


def _spotify_track_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    tracks: list[dict[str, Any]] = []
    for item in (payload or {}).get("items") or []:
        track = item.get("track") if isinstance(item, dict) else None
        if not isinstance(track, dict):
            continue
        if track.get("type") != "track" or not track.get("uri"):
            continue
        if track.get("is_playable") is False:
            continue
        tracks.append(track)
    return tracks


def _spotify_credentials(ctx: ToolContext) -> tuple[str | None, str | None, str]:
    spotify = _spotify_settings(ctx)
    client_id = os.environ.get("SPOTIFY_CLIENT_ID") or spotify.get("client_id")
    client_secret = os.environ.get("SPOTIFY_CLIENT_SECRET") or spotify.get("client_secret")
    market = os.environ.get("SPOTIFY_MARKET") or spotify.get("market") or "US"
    return (
        str(client_id) if client_id else None,
        str(client_secret) if client_secret else None,
        str(market),
    )


def _spotify_settings(ctx: ToolContext) -> dict[str, Any]:
    spotify = ctx.settings.setdefault("spotify", {}) if isinstance(ctx.settings, dict) else {}
    if not isinstance(spotify, dict):
        spotify = {}
        if isinstance(ctx.settings, dict):
            ctx.settings["spotify"] = spotify
    return spotify


def _spotify_market_from_settings(spotify: dict[str, Any]) -> str:
    return str(os.environ.get("SPOTIFY_MARKET") or spotify.get("market") or "US")


def _spotify_any_api_token(ctx: ToolContext) -> str | None:
    user_token = _spotify_user_access_token(ctx)
    if user_token:
        return user_token
    client_id, client_secret, _market = _spotify_credentials(ctx)
    if client_id and client_secret:
        return _spotify_client_credentials_token(client_id, client_secret)
    return None


def _spotify_user_access_token(ctx: ToolContext, *, refresh: bool = True) -> str | None:
    spotify = _spotify_settings(ctx)
    token = spotify.get("access_token")
    expires_at = float(spotify.get("token_expires_at") or 0)
    if token and expires_at > time.time() + 90:
        return str(token)
    if not refresh:
        return str(token) if token and expires_at > time.time() + 90 else None

    refresh_token = spotify.get("refresh_token")
    client_id, client_secret, _market = _spotify_credentials(ctx)
    if not refresh_token or not client_id or not client_secret:
        return str(token) if token and expires_at > time.time() else None

    refreshed = spotify_refresh_access_token(client_id, client_secret, str(refresh_token))
    spotify["access_token"] = refreshed["access_token"]
    spotify["token_expires_at"] = int(time.time() + int(refreshed.get("expires_in", 3600)))
    if refreshed.get("refresh_token"):
        spotify["refresh_token"] = refreshed["refresh_token"]
    ctx.save_settings()
    return str(spotify["access_token"])


def spotify_authorize_url(client_id: str, redirect_uri: str, state: str) -> str:
    return "https://accounts.spotify.com/authorize?" + urlencode(
        {
            "client_id": client_id,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "scope": SPOTIFY_USER_SCOPES,
            "state": state,
            "show_dialog": "true",
        }
    )


def spotify_exchange_code(
    client_id: str,
    client_secret: str,
    code: str,
    redirect_uri: str,
) -> dict[str, Any]:
    basic = b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
    payload = urlencode(
        {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
        }
    ).encode("utf-8")
    return _http_json(
        "https://accounts.spotify.com/api/token",
        data=payload,
        headers={
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )


def spotify_refresh_access_token(client_id: str, client_secret: str, refresh_token: str) -> dict[str, Any]:
    basic = b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
    payload = urlencode(
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        }
    ).encode("utf-8")
    return _http_json(
        "https://accounts.spotify.com/api/token",
        data=payload,
        headers={
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )


def _spotify_client_credentials_token(client_id: str, client_secret: str) -> str:
    basic = b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
    payload = urlencode({"grant_type": "client_credentials"}).encode("utf-8")
    data = _http_json(
        "https://accounts.spotify.com/api/token",
        data=payload,
        headers={
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    token = (data or {}).get("access_token")
    if not token:
        raise ToolExecutionError("Spotify did not return an access token.")
    return str(token)


def _musicbrainz_resolve_isrc(query: str) -> str | None:
    track_name, artist_name = _split_track_artist(query)
    if track_name and artist_name:
        mb_query = f'recording:"{track_name}" AND artist:"{artist_name}"'
    else:
        mb_query = query
    params = urlencode({"query": mb_query, "fmt": "json", "limit": "8"})
    try:
        payload = _http_json(
            f"https://musicbrainz.org/ws/2/recording/?{params}",
            headers={"User-Agent": "OllendiusJarvis/0.1 (local-cli)"},
            timeout=12.0,
        )
    except ToolExecutionError:
        return None

    recordings = (payload or {}).get("recordings") or []
    candidates: list[tuple[int, str]] = []
    for recording in recordings:
        isrcs = recording.get("isrcs") or []
        if not isrcs:
            continue
        score = int(recording.get("score") or 0)
        title = str(recording.get("title") or "")
        artists = " ".join(
            str(credit.get("name") or "")
            for credit in recording.get("artist-credit", [])
            if isinstance(credit, dict)
        )
        score += _text_match_score(title, track_name or query, exact_weight=40)
        if artist_name:
            score += _text_match_score(artists, artist_name, exact_weight=35)
        candidates.append((score, str(isrcs[0])))

    if not candidates:
        return None
    best_score, best_isrc = sorted(candidates, reverse=True)[0]
    return best_isrc if best_score >= 125 else None


def _http_json(
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> Any:
    request = Request(url, data=data, headers=headers or {})
    try:
        with urlopen(request, timeout=timeout, context=_ssl_context()) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ToolExecutionError(f"HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ToolExecutionError(str(exc)) from exc


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _split_track_artist(query: str) -> tuple[str | None, str | None]:
    cleaned = _normalize_music_query_aliases(query)
    cleaned = re.sub(r"\s+(?:on|in)\s+spotify\s*$", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*(?:play|put on)\s+", "", cleaned, flags=re.IGNORECASE)
    by_match = re.match(r"(.+?)\s+by\s+(.+)$", cleaned, flags=re.IGNORECASE)
    if by_match:
        return by_match.group(1).strip(), by_match.group(2).strip()
    dash_match = re.match(r"(.+?)\s+-\s+(.+)$", cleaned)
    if dash_match:
        return dash_match.group(2).strip(), dash_match.group(1).strip()
    return cleaned or None, None


def _spotify_track_score(item: dict[str, Any], track_name: str, artist_name: str | None) -> int:
    score = _text_match_score(str(item.get("name") or ""), track_name, exact_weight=55)
    artist_text = " ".join(
        str(artist.get("name") or "")
        for artist in item.get("artists", [])
        if isinstance(artist, dict)
    )
    if artist_name:
        score += _text_match_score(artist_text, artist_name, exact_weight=40)
    score += min(int(item.get("popularity") or 0), 100) // 10
    return score


def _text_match_score(candidate: str, target: str, *, exact_weight: int) -> int:
    candidate_norm = _normalize_music_text(candidate)
    target_norm = _normalize_music_text(target)
    if not candidate_norm or not target_norm:
        return 0
    if candidate_norm == target_norm:
        return exact_weight
    if target_norm in candidate_norm:
        return exact_weight // 2
    target_words = set(target_norm.split())
    candidate_words = set(candidate_norm.split())
    if target_words and target_words <= candidate_words:
        return exact_weight // 3
    return 0


def _normalize_music_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\([^)]*\)|\[[^]]*]", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _normalize_music_query_aliases(text: str) -> str:
    normalized = " ".join(text.strip().split())
    replacements = {
        r"\bspot\s+a\s+fireplace\b": "Spotify",
        r"\bspot\s+a\s+fi\b": "Spotify",
        r"\bspot\s+if\s+i(?:\s+am)?\b": "Spotify",
        r"\bspots\s+if\s+i(?:\s+am)?\b": "Spotify",
        r"\bspotifi\b": "Spotify",
        r"\bplay\s+with\s+(?:hurry|harry)\b": "Playboi Carti",
        r"\bplayboy\s+(?:party|card|cardi|cart|carty|carti)\b": "Playboi Carti",
        r"\bplay\s+by\s+(?:card|cardi|cart|carty|carti)\b": "Playboi Carti",
    }
    for pattern, replacement in replacements.items():
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    return normalized


def _playlist_alias_key(text: str) -> str:
    return _normalize_music_text(text).replace(" ", "_")


def _spotify_playlist_score(item: dict[str, Any], playlist_name: str) -> int:
    score = _text_match_score(str(item.get("name") or ""), playlist_name, exact_weight=65)
    owner = item.get("owner") if isinstance(item.get("owner"), dict) else {}
    owner_name = str(owner.get("display_name") or owner.get("id") or "") if isinstance(owner, dict) else ""
    if owner_name:
        score += min(10, len(owner_name))
    return score


def spotify_control(ctx: ToolContext, action: str) -> dict[str, Any]:
    action = action.lower().strip()
    allowed = {"playpause", "pause", "play", "next", "previous"}
    if action not in allowed:
        raise ToolExecutionError(f"Unsupported Spotify action: {action}")

    if platform.system() == "Darwin":
        command = "playpause" if action == "playpause" else action
        completed = _run_process(["osascript", "-e", f'tell application "Spotify" to {command}'])
        if completed.returncode != 0:
            raise ToolExecutionError(completed.stderr.strip() or "Spotify control failed.")
        return _success(f"Spotify action: {action}")

    if action == "playpause":
        return open_url(ctx, "spotify:")
    raise ToolExecutionError("Fine-grained Spotify controls are currently implemented for macOS.")


def spotify_shuffle(ctx: ToolContext, enabled: bool = True) -> dict[str, Any]:
    if platform.system() == "Darwin":
        value = "true" if enabled else "false"
        completed = _run_process(["osascript", "-e", f'tell application "Spotify" to set shuffling to {value}'])
        if completed.returncode != 0:
            raise ToolExecutionError(completed.stderr.strip() or "Could not change Spotify shuffle.")
        return _success(f"Spotify shuffle {'on' if enabled else 'off'}.")

    token = _spotify_user_access_token(ctx)
    if token:
        _http_json(
            f"https://api.spotify.com/v1/me/player/shuffle?{urlencode({'state': str(bool(enabled)).lower()})}",
            data=b"",
            headers={"Authorization": f"Bearer {token}"},
        )
        return _success(f"Spotify shuffle {'on' if enabled else 'off'}.")
    raise ToolExecutionError("Spotify shuffle requires macOS Spotify or Spotify login.")


def spotify_current_track(ctx: ToolContext) -> dict[str, Any]:
    if platform.system() == "Darwin":
        completed = _run_applescript(
            'tell application "Spotify"\n'
            "  if player state is stopped then return \"Spotify is stopped.\"\n"
            '  set stateText to (player state as string)\n'
            '  return stateText & ": " & name of current track & " by " & artist of current track\n'
            "end tell"
        )
        if completed.returncode == 0:
            return _success(completed.stdout.strip())
        raise ToolExecutionError(completed.stderr.strip() or "Could not read current Spotify track.")

    token = _spotify_user_access_token(ctx)
    if token:
        payload = _http_json(
            "https://api.spotify.com/v1/me/player/currently-playing",
            headers={"Authorization": f"Bearer {token}"},
        )
        item = (payload or {}).get("item") or {}
        if not item:
            return _success("Spotify is not playing anything.")
        artists = ", ".join(artist.get("name", "") for artist in item.get("artists", []) if isinstance(artist, dict))
        return _success(f"{'Playing' if (payload or {}).get('is_playing') else 'Paused'}: {item.get('name')} by {artists}")
    raise ToolExecutionError("Current track requires macOS Spotify or Spotify login.")


def spotify_volume(ctx: ToolContext, level: int) -> dict[str, Any]:
    bounded = max(0, min(100, int(level)))
    if platform.system() == "Darwin":
        completed = _run_process(
            ["osascript", "-e", f'tell application "Spotify" to set sound volume to {bounded}']
        )
        if completed.returncode != 0:
            raise ToolExecutionError(completed.stderr.strip() or "Could not set Spotify volume.")
        return _success(f"Spotify volume set to {bounded}.")
    raise ToolExecutionError("Spotify volume is currently implemented for macOS.")


def read_file(ctx: ToolContext, path: str, max_chars: int = 12000) -> dict[str, Any]:
    target = _resolve_workspace_path(ctx.workspace_root, path)
    if not target.exists():
        raise ToolExecutionError(f"File does not exist: {path}")
    if not target.is_file():
        raise ToolExecutionError(f"Not a file: {path}")
    content = target.read_text(encoding="utf-8", errors="replace")
    return _success(truncate(content, int(max_chars)), path=str(target), truncated=len(content) > max_chars)


def write_file(ctx: ToolContext, path: str, content: str, append: bool = False) -> dict[str, Any]:
    target = _resolve_workspace_path(ctx.workspace_root, path)
    action = "Append to" if append else "Write"
    ctx.require_confirmation(f"{action} {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with target.open(mode, encoding="utf-8") as file:
        file.write(content)
    return _success(f"{action} {target}", path=str(target), bytes=len(content.encode("utf-8")))


def list_files(
    ctx: ToolContext,
    path: str = ".",
    pattern: str = "*",
    max_results: int = 200,
) -> dict[str, Any]:
    root = _resolve_workspace_path(ctx.workspace_root, path)
    if not root.exists():
        raise ToolExecutionError(f"Path does not exist: {path}")
    if root.is_file():
        return _success(str(root.relative_to(ctx.workspace_root)), files=[str(root.relative_to(ctx.workspace_root))])
    files = []
    for candidate in sorted(root.rglob(pattern)):
        if ".git" in candidate.parts:
            continue
        if candidate.is_file():
            files.append(str(candidate.relative_to(ctx.workspace_root)))
        if len(files) >= max_results:
            break
    return _success("\n".join(files), files=files, truncated=len(files) >= max_results)


def search_files(
    ctx: ToolContext,
    query: str,
    path: str = ".",
    max_results: int = 100,
) -> dict[str, Any]:
    if not query:
        raise ToolExecutionError("Search query is required.")
    root = _resolve_workspace_path(ctx.workspace_root, path)
    matches: list[str] = []
    lowered_query = query.lower()
    for candidate in sorted(root.rglob("*")):
        if ".git" in candidate.parts or not candidate.is_file():
            continue
        try:
            content = candidate.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line_number, line in enumerate(content.splitlines(), start=1):
            if lowered_query in line.lower():
                relative = candidate.relative_to(ctx.workspace_root)
                matches.append(f"{relative}:{line_number}: {line.strip()}")
                break
        if len(matches) >= max_results:
            break
    return _success("\n".join(matches) or "No matches.", matches=matches)


def run_shell(
    ctx: ToolContext,
    command: str,
    cwd: str = ".",
    timeout: int = 120,
) -> dict[str, Any]:
    if not command.strip():
        raise ToolExecutionError("Command is required.")
    if is_dangerous_shell(command) and not ctx.allow_unsafe:
        raise ToolExecutionError(
            "Blocked a potentially destructive shell command. Re-run Ollendius with --allow-unsafe if you truly need it."
        )
    working_dir = _resolve_workspace_path(ctx.workspace_root, cwd)
    if not working_dir.is_dir():
        raise ToolExecutionError(f"Shell cwd is not a directory: {cwd}")
    try:
        timeout_seconds = int(timeout)
    except (TypeError, ValueError) as exc:
        raise ToolExecutionError(f"Invalid shell timeout: {timeout}") from exc
    ctx.require_confirmation(f"Run shell command in {working_dir}: {command}")
    completed = subprocess.run(
        command,
        cwd=working_dir,
        shell=True,
        text=True,
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
        env=os.environ.copy(),
    )
    output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
    return _success(
        truncate(output or f"Command exited with code {completed.returncode}."),
        command=command,
        cwd=str(working_dir),
        exit_code=completed.returncode,
    )


def shutil_which_or(primary: str, fallback: str) -> str:
    import shutil

    return shutil.which(primary) or shutil.which(fallback) or primary


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Open a desktop application by name, such as Spotify, Safari, Cursor, or VS Code.",
            "parameters": {
                "type": "object",
                "properties": {"app_name": {"type": "string"}},
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open a URL or deep link in the default system handler.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "ALWAYS use this tool when the user asks to search, google, or look up information on the web. Do not answer from your own knowledge - open a Google search in the browser so the user can see the results themselves.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spotify_play",
            "description": "Open Spotify and search/play a song, album, or artist. Use spotify_play_playlist for playlists.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spotify_play_playlist",
            "description": "Play a Spotify playlist by exact URI, saved alias, or playlist title. Can shuffle and pick a random track when Spotify API access is configured.",
            "parameters": {
                "type": "object",
                "properties": {
                    "playlist_name": {"type": "string"},
                    "shuffle": {"type": "boolean", "default": True},
                    "random_track": {"type": "boolean", "default": True},
                },
                "required": ["playlist_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spotify_control",
            "description": "Control Spotify playback.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["playpause", "pause", "play", "next", "previous"],
                    }
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spotify_shuffle",
            "description": "Turn Spotify shuffle on or off.",
            "parameters": {
                "type": "object",
                "properties": {"enabled": {"type": "boolean", "default": True}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spotify_current_track",
            "description": "Report the current Spotify track and playback state.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spotify_volume",
            "description": "Set Spotify volume from 0 to 100.",
            "parameters": {
                "type": "object",
                "properties": {"level": {"type": "integer", "minimum": 0, "maximum": 100}},
                "required": ["level"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 12000},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or append a UTF-8 text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean", "default": False},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "pattern": {"type": "string", "default": "*"},
                    "max_results": {"type": "integer", "default": 200},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search text files inside the workspace for a query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                    "max_results": {"type": "integer", "default": 100},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command inside the workspace. Use for coding, builds, tests, and local automation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string", "default": "."},
                    "timeout": {"type": "integer", "default": 120},
                },
                "required": ["command"],
            },
        },
    },
]


class ToolRegistry:
    def __init__(self, context: ToolContext) -> None:
        self.context = context
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "open_app": open_app,
            "open_url": open_url,
            "web_search": web_search,
            "spotify_play": spotify_play,
            "spotify_play_playlist": spotify_play_playlist,
            "spotify_control": spotify_control,
            "spotify_shuffle": spotify_shuffle,
            "spotify_current_track": spotify_current_track,
            "spotify_volume": spotify_volume,
            "read_file": read_file,
            "write_file": write_file,
            "list_files": list_files,
            "search_files": search_files,
            "run_shell": run_shell,
        }

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def run(self, name: str, arguments: dict[str, Any] | str | None) -> dict[str, Any]:
        if name not in self._tools:
            raise ToolExecutionError(f"Unknown tool: {name}")
        parsed: dict[str, Any]
        if arguments is None:
            parsed = {}
        elif isinstance(arguments, str):
            parsed = json.loads(arguments) if arguments.strip() else {}
        else:
            parsed = dict(arguments)
        return self._tools[name](self.context, **parsed)

    def run_for_cli(self, name: str, **arguments: Any) -> dict[str, Any]:
        return self.run(name, arguments)
