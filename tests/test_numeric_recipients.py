import tempfile
import unittest
from pathlib import Path

from katbot.app import KatBotApp
from katbot.config import KatBotConfig
from katbot.llm.mock_llm import MockLLMClient
from katbot.tools.registry import ToolExecutionContext
from katbot.transport.mock import MockTransport


class NumericRecipientTests(unittest.IsolatedAsyncioTestCase):
    async def test_bare_ids_route_only_to_unique_known_conversations(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = KatBotConfig()
            cfg.data_dir = Path(tmp)
            cfg.prompts.base_dir = Path(__file__).resolve().parents[1] / 'prompts'
            cfg.transport.outbox_cross_chat_min_sec = cfg.transport.outbox_cross_chat_max_sec = 0
            transport = MockTransport()
            app = KatBotApp(cfg, transport=transport, llm=MockLLMClient(), capabilities=[])
            try:
                app.db.upsert_chat('group:120', 'group', '测试群')
                app.db.upsert_chat('private:340', 'private', '测试好友')
                app.db.upsert_chat('group:123', 'group', '3400')
                await app.broker.execute('send_message', {'messages': [
                    {'chat_id': '120', 'text': '给群'}, {'chat_id': '340', 'text': '给好友'},
                ]}, ToolExecutionContext('batch'))
                self.assertTrue(await app.outbox.wait_idle(timeout=3))
                app.db.upsert_chat('private:120', 'private', '同号好友')
                for ref in ('120', '34', '3400', 'group:120'):
                    await app.broker.execute('send_message', {'chat_id': ref, 'text': ref}, ToolExecutionContext(ref))
                self.assertCountEqual([(m['chat_id'], m['text']) for m in transport.sent_log], [
                    ('group:120', '给群'), ('private:340', '给好友'), ('group:120', 'group:120'),
                ])
            finally:
                await app.stop()
