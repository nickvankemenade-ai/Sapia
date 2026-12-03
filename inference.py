"""Chat with a Sapia model in the terminal.

    python inference.py sapia.pt --max_tokens 512 --temperature 0.7
    python inference.py runs/sapia --max_tokens 512 --temperature 0.7 --system "You are a helpful assistant."

The model path is a weights file from ``python -m sapia.export``, a training checkpoint, or a
run / checkpoints directory (the newest checkpoint is used). Only load files you created: they
are regular pickled files.

Conversations use the chat template Sapia is trained on (SmolLM2 / ChatML):
``<|im_start|>role\\ncontent<|im_end|>\\n``. A pretrained-only model has seen chat data only in
the anneal phase, so before that point /raw (plain text completion) often works better.
Type /help for commands. Ctrl+C stops a reply; Ctrl+C at the prompt (or /quit) exits.
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional

import torch

from sapia.precision import resolve_precision
from sapia.sample import find_checkpoint, load_model
from sapia.tokenizer import get_tokenizer

HELP = """commands:
  /reset            start a new conversation (keeps the system prompt)
  /system [text]    set the system prompt (no text: clear it); also resets the conversation
  /max N            max tokens per reply
  /temp X           temperature (0 = greedy)
  /topk N           top-k sampling (0 = off)
  /topp X           top-p (nucleus) sampling (1 = off)
  /rep X            repetition penalty (1 = off)
  /seed N           fix the random seed (/seed off: random)
  /raw              toggle plain text completion (no chat template, no history)
  /retry            regenerate the last reply
  /undo             remove the last exchange
  /history          show the conversation
  /settings         show the current settings
  /help             show this help
  /quit             exit"""


class Chat:
    def __init__(self, model, tokenizer, device: torch.device, precision: str, args: argparse.Namespace) -> None:
        self.model, self.tok, self.device = model, tokenizer, device
        self.plan = resolve_precision(precision, device.type)
        self.block = model.cfg.block_size
        self.max_tokens = args.max_tokens
        self.temperature = args.temperature
        self.top_k = args.top_k
        self.top_p = args.top_p
        self.rep = args.repetition_penalty
        self.seed: Optional[int] = args.seed
        self.system: Optional[str] = args.system
        self.raw = args.raw
        self.messages: list[dict] = []
        self.stops = {tokenizer.eot_token, tokenizer.im_end_token}

    # ---- prompt building
    def _turn(self, role: str, content: str) -> list[int]:
        return [self.tok.im_start_token, *self.tok.encode(f"{role}\n{content}"), self.tok.im_end_token,
                *self.tok.encode("\n")]

    def _prompt_ids(self) -> list[int]:
        """System prompt + as many of the latest messages as fit, then the assistant header."""
        budget = self.block - min(self.max_tokens, self.block // 2)
        head = self._turn("system", self.system) if self.system else []
        tail = [self.tok.im_start_token, *self.tok.encode("assistant\n")]
        body: list[int] = []
        for msg in reversed(self.messages):
            turn = self._turn(msg["role"], msg["content"])
            if len(head) + len(turn) + len(body) + len(tail) > budget and body:
                break                                  # older messages no longer fit
            body = turn + body
        ids = head + body + tail
        return ids[-budget:]

    # ---- generation
    @torch.inference_mode()
    def generate(self, ids: list[int], stream: bool = True) -> str:
        if not ids:
            ids = [self.tok.eot_token]
        gen = None
        if self.seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(self.seed)
        room = self.block - len(ids)
        limit = max(0, min(self.max_tokens, room))
        cache = self.model.new_cache(1)
        out: list[int] = []
        printed = ""
        pending = torch.tensor([ids], dtype=torch.long, device=self.device)
        try:
            with self.plan.autocast(self.device.type):
                for _ in range(limit):
                    logits = self.model(pending, cache=cache).logits[:, -1, :].float()
                    if self.rep != 1.0:
                        seen = torch.tensor(sorted(set(ids[-256:] + out)), device=self.device)
                        vals = logits[0, seen]
                        logits[0, seen] = torch.where(vals > 0, vals / self.rep, vals * self.rep)
                    nxt = self.model._sample(logits, self.temperature, self.top_k or None,
                                             self.top_p if self.top_p < 1.0 else None, gen)
                    token = int(nxt.item())
                    if token in self.stops:
                        break
                    out.append(token)
                    pending = nxt.view(1, 1)
                    if stream:
                        text = self.tok.decode(out)
                        if not text.endswith("�"):        # wait for the rest of a multi-byte char
                            print(text[len(printed):], end="", flush=True)
                            printed = text
        except KeyboardInterrupt:
            print(" [stopped]", end="")
        text = self.tok.decode(out)
        if stream:
            print(text[len(printed):] if text.startswith(printed) else "", flush=True)
            if len(out) >= limit and limit < self.max_tokens:
                print("[context full: older messages are dropped next turn; /reset to start over]")
        return text.strip()

    # ---- commands
    def settings(self) -> str:
        return (f"max_tokens {self.max_tokens} | temperature {self.temperature} | top_k {self.top_k} | "
                f"top_p {self.top_p} | repetition_penalty {self.rep} | seed {self.seed} | "
                f"mode {'raw' if self.raw else 'chat'} | context {self.block} | "
                f"system {self.system!r}")

    def command(self, line: str) -> bool:
        """Handle a /command. Returns False to quit."""
        name, _, arg = line[1:].partition(" ")
        name, arg = name.lower(), arg.strip()
        try:
            if name in ("quit", "exit", "q"):
                return False
            elif name == "help":
                print(HELP)
            elif name == "reset":
                self.messages.clear()
                print("[conversation reset]")
            elif name == "system":
                self.system = arg or None
                self.messages.clear()
                print(f"[system prompt {'set' if arg else 'cleared'}; conversation reset]")
            elif name in ("max", "max_tokens"):
                self.max_tokens = max(1, int(arg))
                print(f"[max_tokens {self.max_tokens}]")
            elif name in ("temp", "temperature"):
                self.temperature = max(0.0, float(arg))
                print(f"[temperature {self.temperature}]")
            elif name in ("topk", "top_k"):
                self.top_k = max(0, int(arg))
                print(f"[top_k {self.top_k}]")
            elif name in ("topp", "top_p"):
                self.top_p = min(1.0, max(0.0, float(arg)))
                print(f"[top_p {self.top_p}]")
            elif name in ("rep", "repetition_penalty"):
                self.rep = max(1.0, float(arg))
                print(f"[repetition_penalty {self.rep}]")
            elif name == "seed":
                self.seed = None if arg in ("", "off", "none") else int(arg)
                print(f"[seed {self.seed}]")
            elif name == "raw":
                self.raw = not self.raw
                print(f"[mode {'raw completion' if self.raw else 'chat'}]")
            elif name == "retry":
                if self.messages and self.messages[-1]["role"] == "assistant":
                    self.messages.pop()
                    self.reply()
                else:
                    print("[nothing to retry]")
            elif name == "undo":
                while self.messages and self.messages[-1]["role"] == "assistant":
                    self.messages.pop()
                if self.messages:
                    self.messages.pop()
                print("[last exchange removed]")
            elif name == "history":
                if self.system:
                    print(f"system: {self.system}")
                for msg in self.messages:
                    print(f"{msg['role']}: {msg['content']}")
                if not self.messages:
                    print("[empty]")
            elif name == "settings":
                print(self.settings())
            else:
                print(f"[unknown command /{name}; /help lists them]")
        except ValueError:
            print(f"[bad value for /{name}: {arg!r}]")
        return True

    def reply(self) -> None:
        print("sapia> ", end="", flush=True)
        text = self.generate(self._prompt_ids())
        self.messages.append({"role": "assistant", "content": text})

    def loop(self) -> None:
        print("Type a message, /help for commands, /quit to exit.")
        while True:
            try:
                line = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not line:
                continue
            if line.startswith("/"):
                if not self.command(line):
                    return
                continue
            if self.raw:
                print(line, end="", flush=True)
                self.generate([self.tok.eot_token, *self.tok.encode(line)])   # start of a document
                continue
            self.messages.append({"role": "user", "content": line})
            self.reply()


def reached_chat_phase(meta: dict) -> bool:
    """Whether training reached the anneal phase, where the chat data is (unknown: assume it did)."""
    if meta.get("chat_format"):
        return True
    cfg, seen = meta.get("train_config") or {}, meta.get("tokens_seen")
    total, frac = cfg.get("max_tokens"), cfg.get("anneal_fraction")
    if not (seen and total and frac):
        return True
    return seen >= (1.0 - frac) * total


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python inference.py", description="Chat with a Sapia model in the terminal.")
    p.add_argument("model", help="Weights file (sapia.export), checkpoint, or run/checkpoints directory.")
    p.add_argument("--best", action="store_true", help="With a directory: use best.pt instead of the newest.")
    p.add_argument("--max_tokens", "--max-tokens", type=int, default=256, help="Max tokens per reply.")
    p.add_argument("--temperature", type=float, default=0.7, help="0 = greedy.")
    p.add_argument("--top_k", "--top-k", type=int, default=50, help="0 = off.")
    p.add_argument("--top_p", "--top-p", type=float, default=0.9, help="1 = off.")
    p.add_argument("--repetition_penalty", "--rep", type=float, default=1.1, help="1 = off.")
    p.add_argument("--system", default=None, help="System prompt.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--precision", default="bf16", help="bf16 | fp16 | fp32 (falls back automatically).")
    p.add_argument("--tokenizer", default=None, help="Override the tokenizer recorded in the checkpoint.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--raw", dest="raw", action="store_true", default=None,
                      help="Start in plain text completion mode.")
    mode.add_argument("--chat", dest="raw", action="store_false", help="Start in chat mode.")
    args = p.parse_args(argv)
    try:  # replies can contain characters the Windows console code page cannot encode
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

    if args.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        dev = args.device
    device = torch.device(dev)
    path = find_checkpoint(args.model, best=args.best)
    print(f"loading {path} ...", file=sys.stderr)
    model, meta = load_model(path, device)
    tokenizer = get_tokenizer(args.tokenizer or meta.get("tokenizer") or "smollm2")
    tokens = meta.get("tokens_seen")
    print(f"Sapia | step {meta.get('step')} | {tokens / 1e9:.2f}B tokens | " if tokens else "Sapia | ", end="",
          file=sys.stderr)
    print(f"{model.num_params():,} params | context {model.cfg.block_size} | device {device}", file=sys.stderr)
    if args.raw is None:
        args.raw = not reached_chat_phase(meta)
        if args.raw:
            print("This checkpoint is from before the anneal phase, so it has not seen the chat template yet: "
                  "starting in raw completion mode (/raw or --chat switches to chat).", file=sys.stderr)
    Chat(model, tokenizer, device, args.precision, args).loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
