from __future__ import annotations

import unittest

from ollendius_jarvis.config import JarvisConfig
from ollendius_jarvis.model_router import choose_model, extract_model_selector, looks_like_coding


class ModelRouterTests(unittest.TestCase):
    def test_extract_model_selector(self) -> None:
        model, prompt = extract_model_selector("@qwen2.5-coder:7b build a cli")
        self.assertEqual(model, "qwen2.5-coder:7b")
        self.assertEqual(prompt, "build a cli")

    def test_coding_routes_to_coder_model(self) -> None:
        config = JarvisConfig(data={"default_model": "llama3.2", "models": []})
        model = choose_model("build a python app", config, ["llama3.2", "qwen2.5-coder:7b"])
        self.assertEqual(model, "qwen2.5-coder:7b")

    def test_general_routes_to_default(self) -> None:
        config = JarvisConfig(data={"default_model": "llama3.2", "models": []})
        model = choose_model("hello there", config, ["qwen2.5-coder:7b"])
        self.assertEqual(model, "llama3.2")

    def test_configured_qwen_can_win_for_coding(self) -> None:
        config = JarvisConfig(data={"default_model": "qwen3.5:9b", "models": ["qwen3.5:9b"]})
        model = choose_model("build a python app", config, ["qwen2.5-coder:7b", "qwen3.5:9b"])
        self.assertEqual(model, "qwen3.5:9b")

    def test_spoken_mode_prefers_voice_model_for_general_prompts(self) -> None:
        config = JarvisConfig(
            data={
                "default_model": "qwen3.5:9b",
                "models": ["qwen3.5:9b", "llama3.2:latest"],
                "voice": {"_spoken_reply": True, "voice_model": "llama3.2:latest"},
            }
        )
        self.assertEqual(
            choose_model("open spotify", config, ["qwen3.5:9b", "llama3.2:latest"]),
            "llama3.2:latest",
        )
        self.assertEqual(
            choose_model("code a python app", config, ["qwen3.5:9b", "llama3.2:latest"]),
            "qwen3.5:9b",
        )

    def test_looks_like_coding(self) -> None:
        self.assertTrue(looks_like_coding("fix the test"))
        self.assertFalse(looks_like_coding("what is the weather"))


if __name__ == "__main__":
    unittest.main()
