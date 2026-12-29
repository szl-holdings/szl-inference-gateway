"""Offline checks for the private receiver. No runtime imports or GPU job."""
import hashlib
import json
from unittest.mock import patch

import pytest

from szl_inference_gateway import cosmos_worker as receiver
from szl_inference_gateway.cosmos_profile import COSMOS_MODEL_ID, COSMOS_MODEL_SHA

LEASE = dict(owner="cosmos", state="LEASED", dedicated=True, busy=False,
             lease_id="fixture", gpu_uuid="GPU-unit", issued_at=100, expires_at=250)


@pytest.mark.parametrize("change", [
    {"issued_at": 201}, {"expires_at": 200}, {"expires_at": 401},
    {"issued_at": False}, {"lease_id": ""}, {"gpu_uuid": "GPU-other"},
    {"owner": "other"}, {"dedicated": 1}, {"busy": True}, {"state": "RELEASED"},
])
def test_refuse_bad_lease(change):
    with pytest.raises(ValueError):
        receiver.admit(LEASE | change, "GPU-unit", 200)


@pytest.mark.parametrize("now", [99.99, 250, True, float("nan"), float("inf"), None])
def test_invalid_or_out_of_window_clock(now):
    with pytest.raises(ValueError, match="invalid lease"):
        receiver.admit(LEASE, "GPU-unit", now)


def test_clock_window_is_half_open():
    for now in (100, 100.1, 249.999):
        assert receiver.admit(LEASE, "GPU-unit", now) == "fixture"


def test_private_mount_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(receiver, "LEASE", tmp_path / "missing")
    with pytest.raises(OSError):
        receiver.read_lease()


def test_recheck_lease_and_runtime_revision(tmp_path, monkeypatch):
    from types import SimpleNamespace

    worker = object.__new__(receiver.CosmosWorker)
    worker.uuid = "GPU-unit"
    worker.lease_id = "fixture"
    worker.root = tmp_path / COSMOS_MODEL_SHA
    worker.root.mkdir()
    config = worker.root / "config.json"
    config.write_bytes(b"{}")
    manifest = {"config.json": hashlib.sha256(b"{}").hexdigest()}
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setattr(receiver, "SNAPSHOT_DIGEST", hashlib.sha256(raw).hexdigest())
    worker.files = receiver.verify_snapshot(worker.root)
    worker.processor = SimpleNamespace(tokenizer=SimpleNamespace(name_or_path=str(worker.root)))
    worker.model = SimpleNamespace(device=SimpleNamespace(type="cuda"), training=False,
                                   config=SimpleNamespace(name_or_path=str(worker.root)))
    with patch.object(receiver.time, "time", return_value=200), \
            patch.object(receiver, "read_lease", return_value=LEASE) as read:
        worker._check()
        worker.model.config._commit_hash = COSMOS_MODEL_SHA
        worker._check()
        worker.model.config._commit_hash = "main"
        with pytest.raises(RuntimeError):
            worker._check()
        worker.model.config._commit_hash = COSMOS_MODEL_SHA
        for obj in (worker.processor.tokenizer, worker.model.config):
            obj.name_or_path = "other"
            with pytest.raises(RuntimeError, match="runtime snapshot changed"):
                worker._check()
            obj.name_or_path = str(worker.root)
        config.write_bytes(b"changed")
        with pytest.raises(RuntimeError, match="runtime snapshot changed"):
            worker._check()
        with pytest.raises(RuntimeError, match="snapshot mismatch"):
            receiver.verify_snapshot(worker.root)
        read.return_value = LEASE | {"lease_id": "new"}
        with pytest.raises(RuntimeError, match="lease changed"):
            worker._check()


def test_handler_checks_lease_after_generation():
    worker = object.__new__(receiver.CosmosWorker)
    body = json.dumps(dict(image_b64="iVBORw0KGgo=", prompt="Describe", max_new_tokens=12)).encode()
    with patch.object(receiver, "decode_image", return_value="fixture"), \
            patch.object(worker, "_check") as check, \
            patch.object(worker, "generate", return_value="blue") as generate:
        result = json.loads(worker.handle(body))
        assert result == dict(answer="blue", fallback=False, model=COSMOS_MODEL_ID, revision=COSMOS_MODEL_SHA)
        generate.assert_called_once_with("fixture", "Describe", 12)
        check.side_effect = [None, RuntimeError("lost lease")]
        with pytest.raises(RuntimeError):
            worker.handle(body)


def test_refuse_alias_and_unrecognized_snapshot_files(tmp_path):
    with pytest.raises(RuntimeError, match="unexpected snapshot"):
        receiver.verify_snapshot(tmp_path / "main")
    root = tmp_path / COSMOS_MODEL_SHA
    root.mkdir()
    (root / "adapter_config.json").write_bytes(b"{}")
    with pytest.raises(RuntimeError, match="snapshot mismatch"):
        receiver.verify_snapshot(root)
    (root / "extra").mkdir()
    with pytest.raises(RuntimeError, match="invalid snapshot entry"):
        receiver.verify_snapshot(root)


def test_offline_constructor_disables_external_kernel_resolution(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    root = tmp_path / COSMOS_MODEL_SHA
    root.mkdir()
    monkeypatch.setattr(receiver, "SNAPSHOT_DIGEST", hashlib.sha256(b"{}").hexdigest())
    snapshot = Mock(return_value=str(root))
    processor = Mock()
    processor.from_pretrained.return_value.tokenizer.name_or_path = str(root)
    loader = Mock()
    model = loader.from_pretrained.return_value.eval.return_value
    model.config = SimpleNamespace(name_or_path=str(root))
    model.device.type = "cuda"
    model.training = False
    gpu = SimpleNamespace(name="Blackwell", uuid="GPU-unit")
    cuda = SimpleNamespace(device_count=lambda: 1, get_device_properties=lambda index: gpu)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=processor, AutoModelForMultimodalLM=loader,
    ))
    with patch.object(receiver.time, "time", return_value=200), \
            patch.object(receiver, "read_lease", return_value=LEASE) as read:
        read.return_value = LEASE | {"busy": True}
        with pytest.raises(ValueError, match="invalid lease"):
            receiver.CosmosWorker()
        snapshot.assert_not_called()
        loader.from_pretrained.assert_not_called()
        read.return_value = LEASE
        receiver.CosmosWorker()
    snapshot.assert_called_once_with(COSMOS_MODEL_ID, revision=COSMOS_MODEL_SHA, local_files_only=True)
    processor.from_pretrained.assert_called_once_with(str(root), local_files_only=True, trust_remote_code=False)
    loader.from_pretrained.assert_called_once_with(
        str(root), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype="bf16", use_kernels=False, device_map={"": 0},
    )
