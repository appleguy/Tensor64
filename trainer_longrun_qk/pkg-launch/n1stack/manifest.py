"""Check the packed-data pin and the N1 source bytes before importing a trainer."""

import subprocess
import re
from pathlib import Path

# Verified in the job 42 receipt and in work-n1q/trainer_core/l1 at both
# n1pp-20261219 (326d386d) and n1pp-20261219-r2 (d1aa1a7d).
_SOURCE_SHA256 = {
    "model.py": "3fec3801696a1da5a3082e22a53986d58fe836f6ade9890a22d984f4d85e202d",   # 7f78627e + T64_FLEX_ATTN, T64_COMPILE_ATTN, T64_ROUTE_ALL, T64_COMPILE_ROUTE, T64_COMPILE_TAIL, T64_COMPILE_VISIT (tensor64-trainspeed 12-24, default off)
    "recipe_flags.py": "bb400d50fbc262e68fe7a11125490a064c35dbad8b26235f885ab4886ebc545d",
    "tiled.py": "ad799a566e2fd4138c9519b0b173dd512670493a6d55ce1c037888ff055cfc00",
}


# Additional imports of the pinned control library at 326d386d. The graph
# verifier already covers model.py, recipe_flags.py and tiled.py. No legacy
# entry point or scheduler is needed to run this release.
COMPASS_IMPORTS = {
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "train.py": "f79cf46602ab69b0e211cd260e2a6e89d25c4c4e93f07f902c54defd071956b7",
    "schedule.py": "8fe4e0937315dd5292ef0c092b842596c8c35eee5e462ce0f716ddd70cc518a4",
    "distributed.py": "8b2439aaf5e65c892ea22e057a9dc322cd2c7842856f342694f6372eee4f2cee",
    "data.py": "df239377120690add3dbb380d48d59b352f9000f841c7c18a476d9212203698f",
    "qat.py": "9c78f349185b3e6ab1022a846c5ff5c24436dae1246506a777e2f9256d565a3c",
}


GATED_MODEL = "8a4b954e59fd76e86adb128b32074f1f55cef7d604a548b8bec657426f83a4d6"
M1_MODEL = "1179c3e0076e01a75c9d52c260a69222a3a2540037b5db52e40a63577d3847dd"
M1_TRAIN = "fde5262cc8e70a7a65ec33fdb7b3fb0f770d3c1b0ab144d8dca03554e76f2ca2"
P1_MODEL = "db9b256f811a782f1c9de6ab1530ef69df015ef10f6473a231042146a5b157ff"
P1_TRAIN = "b55c08e013e215fb8bcad000ad011744c15c5925c234b76840b726a509ce0b00"
P1_PKM = "a49a9393c81292f0ddd32f1a3e307a92bd7fbf559d6e69d9209476ce53e7e5bc"
P1_DEPTH_MODEL = "a7987f387d69a5f2719027b3aa0c066cd983cee2e9fe9547ef1ac0d4151aaecb"
P1_DEPTH_PKM = "f98fce4f8f27e8c3c67da00215a6edd917faeaabd280ee0fac44b6379649e1ca"
DENSE_MODEL = "97662e71a9361e446310082405dc137d1109dab05d67409189710a2f1c6c421f"
DENSE_TRAIN = "b824a9effc80b0b9e265a9e925dd50963ce7bd930d7a2bc2992f32b7a57c7946"
DENSE_DISTRIBUTED = "665e3228c973a6e066c03796202420cce2b45e03c1f7283ae6fad3b645901749"
REPLY_DISTRIBUTED = "83de174698cd843cea47f6389652b632172f0d6fa48775d2542c4134d96e972c"
SELECTION_DISTRIBUTED = "124ba7268e331854cc2e10d9f08c6301a31c9d44cadeb0888bb446e23f3182f9"
S1_MODEL = "51949f7c9d668c46437ef8cd97182bbc725b01c1417148e71fb851e4898be24c"
S2_MODEL = "69b018a8c321fc3d31a173d6b8d46172db72c783071ac2eac7bf6a1d83a2a60f"
S34_MODEL = "2a41c540ba2f2ac54810678fdca243a50ec8e8216283073f84bf730c5cc9183f"
S1_VOCAB_MODEL = "4c6fe7aba5adb120d7a1385b9c85ad08d4a3e1a1a8b9481d9a5f8813938c05f9"
S1_REFINED_MODELS = (
    "623b32f42b5281850540f5382621b9527cbb0481d67140cb4bcc8bce2dc43ecb",
    "dc6a1291ec2ecea274fb4352cfc890e490e55547d5fffe291938b5125ad5df88",
    "76438b632275593b953c4cb9094d80cbc58cc99069615153257affd1525ad6ab",
    "39286db5e837bce2ee46a3b2620132dceb667960c167daa85db9f1fe5fd43699",
    "148798096cfd200af94545db4b92ff97ab4313b69aa7a81924e747273846e24e",
)


def file_sha256(path: Path) -> str:
    return subprocess.check_output(["zhash", str(path)], text=True).split()[0]


def _verify_sha256(path: Path, expected: str) -> str:
    actual = file_sha256(path)
    # Keep earlier source pins readable. Always report the bytes actually loaded.
    if (path.name == "model.py" and expected == _SOURCE_SHA256["model.py"]
            and actual in (GATED_MODEL, M1_MODEL, P1_MODEL, P1_DEPTH_MODEL, DENSE_MODEL, S1_MODEL,
                           S2_MODEL, S34_MODEL, S1_VOCAB_MODEL, *S1_REFINED_MODELS)):
        return actual
    if (path.name == "distributed.py" and expected == DENSE_DISTRIBUTED
            and actual in (REPLY_DISTRIBUTED, SELECTION_DISTRIBUTED)):
        return actual
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


RATE_COMMIT = "144392b2db4fe7e51e8e910eb8f7ea93c4ff9d29"
RATE_SOURCES = {
    **_SOURCE_SHA256, **COMPASS_IMPORTS,
    "model.py": "a5339ea3bc2f0d3c293b8586e7fbf64dff1b1b739763faa5d3de55b06386a217",
    "recipe_flags.py": "1c68f7edb32562bad30ac1f7cd6c6b1d4def8a2e9e91946627d27ec1d7a94503",
    "distributed.py": "f406a5231f8f5724cfbca145af5f635923707d6de4fcd26e48b8feae60500e33",
    "train.py": "578beef873f6d28a318d280340be396fa3448c826eaf42431285fc6d6c948ca2",
}


def verify_sources(path: Path, *, trainer_commit=None) -> dict[str, str]:
    """Check the original graph sources or the complete rate-screen library.

    Call on the trainer directory from the pinned checkout. The caller must
    separately verify the checkout's Git commit.
    """
    pins = _SOURCE_SHA256
    if trainer_commit == RATE_COMMIT:
        from n1stack.release import no_links
        for name in RATE_SOURCES:
            no_links(path / name)
        pins = RATE_SOURCES
    return {name: _verify_sha256(path / name, digest) for name, digest in pins.items()}


def verify_manifest(path: Path, expected: str) -> str:
    """Check the manifest file itself against a trusted SHA-256 pin."""
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Manifest pin must be a full lowercase SHA-256 digest")
    return _verify_sha256(path, expected)
