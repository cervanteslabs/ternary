import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("patcher", ROOT / "scripts" / "patch_llama_cpp_spanislm.py")
patcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(patcher)

# Two classes share the same set_vocab body, as in llama.cpp conversion/glm.py.
GLM = (
    "class Glm4MoeModel:\n"
    "    def set_vocab(self):\n        return self._set_vocab_glm()\n\n"
    "class Glm4MoeLiteModel:\n"
    "    def set_vocab(self):\n        return self._set_vocab_glm()\n"
)
OLD = GLM.replace(
    "    def set_vocab(self):\n        return self._set_vocab_glm()",
    "    def set_vocab(self):\n        try:\n            return self._set_vocab_glm()\n"
    "        except KeyError:\n            return self._set_vocab_gpt2()",
    1,
)


def _glm_result(tmp_path: Path, text: str) -> tuple[str, str]:
    conv = tmp_path / "conversion"
    conv.mkdir()
    (conv / "glm.py").write_text(text, encoding="utf-8")
    results = patcher.apply_patches(tmp_path)
    return next(r for r in results if "glm.py" in r), (conv / "glm.py").read_text(encoding="utf-8")


def test_clean_tree_patches_only_first_class(tmp_path: Path) -> None:
    res, text = _glm_result(tmp_path, GLM)
    assert res.startswith("PATCHED")
    assert text.count('if "[gMASK]" in tokenizer.get_added_vocab():') == 1
    assert text.split("class Glm4MoeLiteModel")[1] == GLM.split("class Glm4MoeLiteModel")[1]


def test_old_patch_is_refused_and_file_untouched(tmp_path: Path) -> None:
    res, text = _glm_result(tmp_path, OLD)
    assert res.startswith("OLD_PATCH")
    assert text == OLD
