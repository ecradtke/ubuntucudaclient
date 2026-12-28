"""Tests for the installer and service layer (run: python -m pytest scripts/tests)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "ai"), str(ROOT / "web")]
import install_llama  # noqa: E402
import k13svc  # noqa: E402
import k13_models  # noqa: E402
import llama_chat  # noqa: E402


def release(tag, *names):
    return {"tag_name": tag, "assets": [{"name": n.format(t=tag)} for n in names]}


PROGRAM, RUNTIME = "llama-{t}-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-{t}-bin-ubuntu-cuda-12.8-x64.tar.gz"


def test_pick_assets_skips_releases_without_both_cuda_archives():
    rels = [release("v1.2.0"), release("b3", PROGRAM), release("b2", RUNTIME, PROGRAM, "llama-{t}-bin-win-cuda-12.8-x64.zip")]
    rel, program, runtime = install_llama.pick_assets(rels, "cuda", "12", "x64")
    assert (rel["tag_name"], program["name"], runtime["name"]) == ("b2", PROGRAM.format(t="b2"), RUNTIME.format(t="b2"))
    assert install_llama.pick_assets(rels, "cuda", "13", "x64") is None


def test_env_values(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# note\nA=1\nB=\nPIN='x y'\n")
    k13svc.set_env_value("A", "2", path=env)
    k13svc.set_env_value("NEW", "a b", "why", path=env)
    assert k13svc.read_env(env) == {"A": "2", "B": "", "PIN": "x y", "NEW": "a b"}
    assert k13svc.Env(env).get("B", "default") == "default"


def test_unit_escapes_systemd_specials():
    assert k13svc._unit_quote('/home/me/100% "$x"') == '"/home/me/100%% \\"$$x\\""'


def test_portal_and_server_agree_on_context_sizes():
    assert {m.repo: m.context for m in k13_models.CURATED_LLMS} == llama_chat.CHAT_MODELS


def test_old_default_model_moves_to_the_new_one_once(tmp_path):
    old, new = k13svc.OLD_CHAT_MODEL, k13svc.DEFAULT_CHAT_MODEL
    env = tmp_path / ".env"
    template = f"K13_HOST=192.168.4.50\n{k13svc.OLD_MODEL_NOTE}\nCHAT_MODEL="
    env.write_text(template + old + "\n")
    assert new in k13svc.adopt_default_model(env)
    assert k13svc.read_env(env) == {"K13_HOST": "192.168.4.50", "CHAT_MODEL": new}
    k13svc.set_env_value("CHAT_MODEL", old, path=env)     # going back to Qwen3 8B later is kept
    assert k13svc.adopt_default_model(env) == ""
    assert k13svc.read_env(env)["CHAT_MODEL"] == old
    env.write_text(template + "/models/mine.gguf\n")      # so is a model of your own
    k13svc.adopt_default_model(env)
    assert k13svc.read_env(env)["CHAT_MODEL"] == "/models/mine.gguf"


def test_default_model_is_the_same_everywhere():
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert k13svc.MODEL_NOTE in template and f"\nCHAT_MODEL={k13svc.DEFAULT_CHAT_MODEL}\n" in template
    assert llama_chat.DEFAULT_CHAT_MODEL == k13svc.DEFAULT_CHAT_MODEL
    assert [m.repo for m in k13_models.CURATED_LLMS if m.default] == [k13svc.DEFAULT_CHAT_MODEL]
