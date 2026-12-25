"""serve/test_prompt_encoder.py - #567's incremental prompt encoding with #537's plain spans: every prompt's ids
are those of a full encode, and a turn reuses the previous one's.

    python -m unittest serve.test_prompt_encoder -v
"""
from __future__ import annotations

import random
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402
from strata_tokenizer import PromptEncoder, plain_agree_until  # noqa: E402


class ThinkTokenizer(ByteTokenizer):
    """ByteTokenizer whose <think> / </think> are specials matched even without parse_special (type 4), as in the
    Qwen vocabulary: the case #537's plain spans exist for."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")


PIECES = ["<|im_start|>user\n", "<|im_end|>\n", "<think>", "</think>", "hello ", "é你 ", "<|im_sta", "x" * 7,
          "<|im_start|>assistant\n", "</thi", "\n\n", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>"]


def spans_of(text, rng):
    """Random plain spans over the specials' texts (<think>, </think>, <|im_start|>, ...), as unmark_think_literals
    marks the ones quoted inside a message."""
    matches = re.finditer("|".join(map(re.escape, ThinkTokenizer.SPECIALS)), text)
    return tuple((m.start(), m.end()) for m in matches if rng.random() < 0.5)   # finditer: left to right, no overlap


class PairTokenizer(ThinkTokenizer):
    """Two spaces, two newlines and "ab" are one id each, as BPE merges them; a model may still write them as two."""
    PAIRS = {b"  ": 600, b"\n\n": 601, b"ab": 602}

    def encode_marked(self, text, parse_special=False, plain=()):
        ids, marks = super().encode_marked(text, parse_special, plain)
        out, at, i = [], {0: 0}, 0
        while i < len(ids):
            pair = self.PAIRS.get(bytes(ids[i:i + 2])) if max(ids[i:i + 2]) < 256 else None
            out.append(ids[i] if pair is None else pair)
            i += 1 if pair is None else 2
            at[i] = len(out)
        return out, [(end, at[n]) for end, n in marks]

    def decode(self, ids, errors="replace"):
        back = {v: k for k, v in self.PAIRS.items()}
        return super().decode([b for t in ids for b in (back[t] if t in back else (t,))], errors)


class Replies(unittest.TestCase):
    """STRATA_EXACT_REPLY_IDS: a reply sent back keeps the ids the model wrote it with."""
    HEAD = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    NEXT = "\n<|im_start|>user\nand then?<|im_end|>\n<|im_start|>assistant\n<think>\n"

    def setUp(self):
        self.tok, self.end = PairTokenizer(), PairTokenizer().encode("<|im_end|>", True)
        self.enc = PromptEncoder(self.tok)

    def loose(self, text):
        """`text` as a model may write it: specials as such, every pair as two ids."""
        return ThinkTokenizer().encode(text, True)

    def test_the_next_turn_has_the_models_ids(self):
        for stop in (self.end, []):                         # with and without the end token among the reply's ids
            enc = PromptEncoder(self.tok)
            ids, reply = enc.encode(self.HEAD), self.loose("ab  so\n</think>\n\nab, yes") + stop
            self.assertTrue(enc.add_reply(ids, reply))
            text = self.HEAD + "ab  so\n</think>\n\nab, yes<|im_end|>" + self.NEXT
            got = enc.encode(text)
            self.assertEqual(got, ids + reply + self.tok.encode(("" if stop else "<|im_end|>") + self.NEXT, True))
            self.assertNotEqual(got, self.tok.encode(text, True))
            self.assertEqual(self.tok.decode(got), text)
            # and the turn after that still has them
            self.assertEqual(enc.encode(text + "ab<|im_end|>\n")[:len(got)], got)

    def test_without_add_reply_it_is_the_full_encode(self):
        self.enc.encode(self.HEAD)
        text = self.HEAD + "ab  so\n</think>\n\nab<|im_end|>" + self.NEXT
        self.assertEqual(self.enc.encode(text), self.tok.encode(text, True))

    def test_a_changed_reply_keeps_only_what_is_before_the_change(self):
        ids, reply = self.enc.encode(self.HEAD), self.loose("ab\n</think>\n\nthe ab answer is long enough") + self.end
        self.enc.add_reply(ids, reply)
        text = self.HEAD + "ab\n</think>\n\nthe ab answer is long ENOUGH<|im_end|>" + self.NEXT
        got = self.enc.encode(text)
        cut = len(ids) + reply.index(self.tok.encode("</think>", True)[0]) + 1
        self.assertEqual(got[:cut], (ids + reply)[:cut])
        self.assertEqual(got[cut:], self.tok.encode(text[text.index("</think>") + 8:], True))

    def test_a_quoted_special_is_text(self):
        # the reply spells </think> with ordinary bytes; the next prompt marks it as text: the ids are the reply's
        ids = self.enc.encode(self.HEAD)
        reply = self.loose("x</think>") + list(b"write </think>  here") + self.end
        self.enc.add_reply(ids, reply)
        text = self.HEAD + "x</think>write </think>  here<|im_end|>" + self.NEXT
        a = text.rindex("</think>")
        self.assertEqual(self.enc.encode(text, ((a, a + 8),))[:len(ids + reply)], ids + reply)
        # the same text where it is a real tag: nothing of the quoted one is reused
        self.enc.add_reply(self.enc.encode(self.HEAD), reply)
        self.assertEqual(self.enc.encode(text)[len(ids) + 2:], self.tok.encode(text[text.index("</think>") + 8:], True))

    def test_what_is_not_kept(self):
        ids = self.enc.encode(self.HEAD)
        self.assertFalse(self.enc.add_reply(ids, []))
        self.assertFalse(self.enc.add_reply(ids, list("é".encode())[:1]))          # cut inside a character
        self.assertFalse(self.enc.add_reply([1, 2, 3], [65]))                       # not a kept prompt
        self.assertEqual(len(self.enc.entries), 1)
        self.assertTrue(self.enc.add_reply(ids + [65], [66] + self.end))            # a forced opening the server added
        self.assertEqual(self.enc.encode(self.HEAD + "AB<|im_end|>" + self.NEXT)[:len(ids) + 3], ids + [65, 66] + self.end)

    def test_random_chats_keep_their_text(self):
        rng = random.Random(11)
        for conv in range(200):
            enc, text = PromptEncoder(self.tok), self.HEAD
            for turn in range(5):
                ids = enc.encode(text)
                self.assertEqual(self.tok.decode(ids), text)
                said = "".join(rng.choice(["ab", "  ", "\n\n", "é你", "</think>", "<|im_sta", "word "]) for _ in range(rng.randint(1, 9)))
                reply = self.loose(said) + (self.end if rng.random() < 0.7 else [])
                self.assertTrue(enc.add_reply(ids, reply))
                if rng.random() < 0.25:
                    said = said[:rng.randrange(len(said) + 1)] + "!"                # the client changed it
                    text += said + "<|im_end|>" + self.NEXT
                    self.assertEqual(self.tok.decode(enc.encode(text)), text)
                else:
                    text += said + "<|im_end|>" + self.NEXT
                    with self.subTest(conv=conv, turn=turn):
                        self.assertEqual(enc.encode(text)[:len(ids + reply)], ids + reply)


class Units(unittest.TestCase):
    def test_plain_agree_until(self):
        self.assertEqual(plain_agree_until((), (), 50), 50)
        self.assertEqual(plain_agree_until(((5, 13),), ((5, 13),), 50), 50)
        self.assertEqual(plain_agree_until(((5, 13),), (), 50), 5)
        self.assertEqual(plain_agree_until(((5, 13),), ((5, 9),), 50), 9)
        self.assertEqual(plain_agree_until(((60, 70),), (), 50), 50)          # beyond the shared text: no matter
        self.assertEqual(plain_agree_until(((5, 13), (20, 28)), ((5, 13),), 50), 20)

    def test_same_ids_as_a_full_encode(self):
        tok = ThinkTokenizer()
        rng = random.Random(7)
        for conv in range(300):
            enc = PromptEncoder(tok)
            text, plain = "", ()
            for turn in range(8):
                text += "".join(rng.choice(PIECES) for _ in range(rng.randint(1, 12)))
                if rng.random() < 0.6:
                    plain = spans_of(text, rng)                     # the spans may change in the shared part too
                with self.subTest(conv=conv, turn=turn):
                    self.assertEqual(enc.encode(text, plain), tok.encode(text, True, plain))
                if rng.random() < 0.2 and len(text) > 10:              # an edit: a client re-rendering its history
                    cut = rng.randrange(len(text))
                    text = text[:cut]
                    plain = tuple((a, b) for a, b in plain if b <= cut)

    def test_a_turn_reuses_the_previous_one(self):
        tok = ThinkTokenizer()
        enc = PromptEncoder(tok)
        # as a chat turn: the earlier prompt goes on past its last special (the answer being written), and the
        # next one shares it up to there - the resume point needs max_special_len characters after it
        base = "<|im_start|>user\n" + "quoted </think> here " * 200 + "<|im_end|>\n<|im_start|>assistant\nan answer"
        plain = tuple((i, i + 8) for i in range(len(base)) if base.startswith("</think>", i))
        enc.encode(base, plain)
        more = base + " that goes on<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n"
        self.assertEqual(enc.encode(more, plain), tok.encode(more, True, plain))
        self.assertGreater(enc.last_reused, len(base) // 2)
        # the same text with the quoted </think> no longer plain: nothing before it may be reused past its start
        self.assertEqual(enc.encode(more, ()), tok.encode(more, True, ()))
        self.assertLessEqual(enc.last_reused, plain[0][0])


class Served(unittest.TestCase):
    def test_quoted_think_across_turns(self):
        tok = ThinkTokenizer()
        template = ChatTemplate(ROOT / "serve/chat_template.jinja")
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=1 << 20), tok, template)
        full = Service(MockEngine(tok, "</think>\n\nok", max_context=1 << 20), tok, template)
        full.prompts = None                                        # the reference: a full encode every time
        self.assertIsNotNone(svc.prompts)
        msgs = [{"role": "system", "content": "Explain tags."}]
        for turn in range(5):
            msgs.append({"role": "user", "content": f"turn {turn}: what does </think> mean? <think> too " * 3})
            got, want = svc.encode_prompt(msgs, None, {}), full.encode_prompt(msgs, None, {})
            self.assertEqual(got, want)
            if turn:
                self.assertGreater(svc.prompts.last_reused, 0)
            msgs.append({"role": "assistant", "content": "It closes the reasoning: </think> is a marker."})

    def service(self, max_context=1 << 22):
        tok = ByteTokenizer()
        return Service(MockEngine(tok, "ok", max_context=max_context), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_another_conversation_does_not_evict_the_first(self):
        """A subagent beside the main conversation: every rendered prompt starts with the template's header, which
        must not make the second client's prompt a continuation of the first's entry."""
        svc = self.service()
        turn2 = [{"role": "user", "content": "a long question " * 500}, {"role": "assistant", "content": "answer"},
                 {"role": "user", "content": "next"}]
        svc.encode_prompt(turn2, None, {})
        svc.encode_prompt([{"role": "user", "content": "one unrelated prompt " * 300}], None, {})
        self.assertEqual(len(svc.prompts.entries), 2)
        turn3 = turn2 + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "more"}]
        svc.encode_prompt(turn3, None, {})
        self.assertGreater(svc.prompts.last_reused, len(turn2[0]["content"]))
        self.assertEqual(len(svc.prompts.entries), 2)           # turn 3 replaced turn 2, the other one stayed

    def test_a_refused_prompt_is_not_kept(self):
        svc = self.service(max_context=4096)
        svc.fit_max_tokens = False   # the strict mode refuses an over-long max_tokens (the default now shortens it)
        msgs = [{"role": "user", "content": "kept " * 20}]
        svc.prepare(msgs, None, {}, 16)
        refused = msgs + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "more " * 20}]
        full = self.service(max_context=4096)
        full.prompts = None
        refused_ids = full.encode_prompt(refused, None, {})
        with self.assertRaisesRegex(ValueError, "exceeds the context"):
            svc.prepare(refused, None, {}, 1 << 20)
        self.assertNotIn(refused_ids, [e[2] for e in svc.prompts.entries])
        self.assertNotIn(full.render_prompt(refused, None, {}), [e[0] for e in svc.prompts.entries])

    def test_random_messages_equal_a_full_encode(self):
        """Messages quoting control-token texts and <think> tags at random, growing, edited and cut back between
        requests: the incremental encoder's ids are the full encode's, 2400 prompts."""
        tok = ThinkTokenizer()
        template = ChatTemplate(ROOT / "serve/chat_template.jinja")
        svc = Service(MockEngine(tok, "ok", max_context=1 << 20), tok, template)
        full = Service(MockEngine(tok, "ok", max_context=1 << 20), tok, template)
        full.prompts = None
        rng = random.Random(567)
        quoted = ThinkTokenizer.SPECIALS + ["<|im_sta", "</thi"]
        words = ["hello ", "é你 ", "x" * 9, "\n", "tool "]

        def text():
            return "".join(rng.choice(quoted if rng.random() < 0.4 else words) for _ in range(rng.randint(1, 10)))

        reused = 0
        for conv in range(300):
            msgs = [{"role": "system", "content": text()}]
            for turn in range(8):
                msgs.append({"role": "user", "content": text()})
                if rng.random() < 0.15:                             # an earlier turn edited by the client
                    msgs[rng.randrange(len(msgs))]["content"] = text()
                if rng.random() < 0.1 and len(msgs) > 2:            # a shorter conversation
                    msgs = msgs[:rng.randrange(1, len(msgs))] + msgs[-1:]
                with self.subTest(conv=conv, turn=turn):
                    self.assertEqual(svc.encode_prompt(msgs, None, {}), full.encode_prompt(msgs, None, {}))
                reused += svc.prompts.last_reused > 0
                msgs.append({"role": "assistant", "content": text()})
        self.assertGreater(reused, 1000)


if __name__ == "__main__":
    unittest.main()
