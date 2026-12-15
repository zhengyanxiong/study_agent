import os
import unittest
from unittest.mock import patch

from llama_agent import llama
from llama_agent.config import EmbeddingConfig


class EmbeddingConfigTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.env = self.enterContext(patch("llama_agent.config.dotenv_values", return_value={}))
        llama._get_index.cache_clear()
        self.addCleanup(llama._get_index.cache_clear)

    def test_defaults_and_fallback(self):
        self.assertIsNone(EmbeddingConfig.resolve())
        self.env.return_value = {"OPENAI_API_KEY": "shared", "OPENAI_BASE_URL": "https://chat.test/v1/"}
        self.assertEqual(
            EmbeddingConfig.resolve(),
            EmbeddingConfig("text-embedding-3-small", "shared", "https://chat.test/v1"),
        )
        os.environ["EMBEDDING_API_KEY"] = "dedicated"
        self.assertEqual(EmbeddingConfig.resolve().base_url, "https://api.openai.com/v1")

    def test_custom_endpoint_does_not_inherit_chat_key(self):
        os.environ.update(OPENAI_API_KEY="shared", EMBEDDING_BASE_URL="https://embed.test/v1")
        with self.assertRaisesRegex(ValueError, "EMBEDDING_API_KEY"):
            EmbeddingConfig.resolve()

    def test_custom_model_and_cache(self):
        self.env.return_value = {
            "EMBEDDING_MODEL": "file-model",
            "EMBEDDING_API_KEY": "dedicated",
            "EMBEDDING_BASE_URL": "https://embed.test/v1/",
        }
        os.environ["EMBEDDING_MODEL"] = "custom-model"
        with patch("llama_agent.llama.VectorStoreIndex") as index:
            llama.search_docs("queue")
            model = index.call_args.kwargs["embed_model"]
            self.assertEqual(model.model_name, "custom-model")
            self.assertEqual(model.api_key, "dedicated")
            self.assertEqual(model.api_base, "https://embed.test/v1")
            self.assertNotIn("dedicated", repr(EmbeddingConfig.resolve()))
            llama.search_docs("queue")
            self.assertEqual(index.call_count, 1)
            os.environ["EMBEDDING_MODEL"] = "new-model"
            llama.search_docs("queue")
            self.assertEqual(index.call_count, 2)

    def test_offline_skips_config(self):
        self.assertIn("INC-204", llama.search_docs("INC-204", offline=True))
        self.env.assert_not_called()
