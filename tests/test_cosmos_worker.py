"""Offline checks for the private receiver. No runtime imports or GPU job."""
import hashlib
import json
import os
from types import SimpleNamespace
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


@pytest.fixture
def scheduler_file(tmp_path, monkeypatch):
    path = tmp_path / "lease.json"
    path.write_text(json.dumps(LEASE))
    path.chmod(0o444)
    monkeypatch.setattr(receiver, "LEASE", path)
    # CI is unprivileged. Preserve real descriptor, file type and permission bits.
    real_fstat = os.fstat
    with patch.object(receiver.os, "fstat", side_effect=lambda fd: SimpleNamespace(
            st_mode=real_fstat(fd).st_mode, st_uid=0)):
        yield path


def test_lease_mount_rechecked_on_every_open(scheduler_file):
    expected = scheduler_file.stat()

    def mount(fd):
        info = os.stat(fd)
        assert (info.st_dev, info.st_ino) == (expected.st_dev, expected.st_ino)
        return SimpleNamespace(f_flag=os.ST_RDONLY | os.ST_NOSUID)

    with patch.object(receiver.os, "fstatvfs", side_effect=mount) as check:
        assert receiver.read_lease() == LEASE
        check.assert_called_once()
    with patch.object(receiver.os, "fstatvfs", return_value=SimpleNamespace(f_flag=os.ST_NOSUID)):
        with pytest.raises(PermissionError, match="writable lease mount"):
            receiver.read_lease()


@pytest.mark.parametrize("error", [OSError(), NotImplementedError(), AttributeError()])
def test_lease_mount_unreadable_refused_before_parse(scheduler_file, error):
    with patch.object(receiver.os, "fstatvfs", side_effect=error), \
            patch.object(receiver, "_object") as parse:
        with pytest.raises(PermissionError, match="lease mount unverified"):
            receiver.read_lease()
        parse.assert_not_called()


@pytest.fixture
def readonly_mount(monkeypatch):
    # Only mock the platform syscall. Exercise real inventory and manifest checks.
    flags = SimpleNamespace(f_flag=os.ST_RDONLY)
    monkeypatch.setattr(receiver.os, "statvfs", lambda path: flags)
    return flags


def test_recheck_lease_and_runtime_revision(tmp_path, monkeypatch, readonly_mount):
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
        readonly_mount.f_flag = 0
        with pytest.raises(RuntimeError, match="writable snapshot mount"):
            worker._check()
        readonly_mount.f_flag = os.ST_RDONLY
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


@pytest.mark.parametrize("writable_at", [None, "start", "hash", "processor"])
def test_offline_constructor_disables_external_kernel_resolution(tmp_path, monkeypatch, readonly_mount, writable_at):
    import sys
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

        def remount(*args, **kwargs):
            readonly_mount.f_flag = 0
            return processor.from_pretrained.return_value

        if writable_at == "start":
            readonly_mount.f_flag = 0
            monkeypatch.setattr(receiver, "verify_snapshot", lambda _: pytest.fail("hashed a writable cache"))
        elif writable_at == "hash":
            original = receiver.verify_snapshot

            def verify(path):
                files = original(path)
                remount()
                return files

            monkeypatch.setattr(receiver, "verify_snapshot", verify)
        elif writable_at == "processor":
            processor.from_pretrained.side_effect = remount

        if writable_at:
            with pytest.raises(RuntimeError, match="writable snapshot mount"):
                receiver.CosmosWorker()
            assert processor.from_pretrained.call_count == int(writable_at == "processor")
            loader.from_pretrained.assert_not_called()
            return
        receiver.CosmosWorker()
    snapshot.assert_called_once_with(COSMOS_MODEL_ID, revision=COSMOS_MODEL_SHA, local_files_only=True)
    processor.from_pretrained.assert_called_once_with(str(root), local_files_only=True, trust_remote_code=False)
    loader.from_pretrained.assert_called_once_with(
        str(root), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype="bf16", use_kernels=False, device_map={"": 0},
    )


@pytest.mark.parametrize("bad", [None, {}, LEASE | {"busy": True},
                                 LEASE | {"expires_at": 200}, LEASE | {"gpu_uuid": ""}])
def test_unleased_start_never_imports_gpu_or_model_dependencies(bad, monkeypatch):
    import builtins

    original = builtins.__import__

    def guard(name, *args, **kwargs):
        if name in {"torch", "transformers", "huggingface_hub"}:
            pytest.fail(f"imported {name} before lease admission")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    with patch.object(receiver.time, "time", return_value=200), \
            patch.object(receiver, "read_lease", return_value=bad) as read:
        if bad is None:
            read.side_effect = FileNotFoundError("private mount")
        with pytest.raises((FileNotFoundError, ValueError)):
            receiver.CosmosWorker()


@pytest.fixture
def blackwell(monkeypatch):
    import sys

    gpu = SimpleNamespace(name="NVIDIA Blackwell", uuid="unit")
    cuda = SimpleNamespace(device_count=lambda: 1, get_device_properties=lambda index: gpu)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(receiver.time, "time", lambda: 200)
    return gpu


@pytest.mark.parametrize("change", [{"lease_id": "other"}, {"busy": True},
                                    {"gpu_uuid": "GPU-other"}, {"expires_at": 200}])
def test_discovery_rechecks_reservation_before_model_import(blackwell, change, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with patch.object(receiver, "read_lease", side_effect=[LEASE, LEASE | change]) as read:
        with pytest.raises((ValueError, RuntimeError)):
            receiver.CosmosWorker()
        assert read.call_count == 2


def test_device_evidence_is_independent_of_scheduler(blackwell):
    blackwell.uuid = "GPU-different"
    with patch.object(receiver, "read_lease", return_value=LEASE):
        with pytest.raises(ValueError, match="invalid lease"):
            receiver.startup_device()


def test_preflight_accepts_same_lease_renewal_without_serving(blackwell, capsys):
    renewed = LEASE | {"issued_at": 190, "expires_at": 490}
    with patch.object(receiver, "read_lease", side_effect=[LEASE, renewed]):
        assert receiver.main() == 0
    assert json.loads(capsys.readouterr().out) == {
        "schema": "szl.cosmos.device-check/v1", "result": "LEASE_AND_DEVICE_MATCH",
        "serving_verified": False, "execution_authority": False,
    }


@pytest.mark.parametrize("error,reason", [
    (FileNotFoundError("private"), "LEASE_MISSING"),
    (PermissionError("private"), "LEASE_UNTRUSTED"),
    (ValueError("private"), "LEASE_INVALID"),
    (OSError("private"), "LEASE_UNAVAILABLE"),
])
def test_preflight_does_not_echo_lease_or_exception(error, reason, capsys):
    with patch.object(receiver, "read_lease", side_effect=error):
        assert receiver.main() == 1
    out = capsys.readouterr()
    assert not out.err
    assert json.loads(out.out) == {
        "schema": "szl.cosmos.device-check/v1", "result": reason,
        "serving_verified": False, "execution_authority": False,
    }


@pytest.mark.parametrize("case", ["unavailable", "changed", "other", "expired"])
def test_preflight_denies_device_errors_and_drift(case, blackwell, capsys):
    second, reason = LEASE, "LEASE_INVALID"
    if case == "unavailable":
        blackwell.uuid = None
        reason = "DEVICE_UNAVAILABLE"
    elif case == "changed":
        second = LEASE | {"lease_id": "reassigned"}
        reason = "LEASE_CHANGED"
    elif case == "other":
        blackwell.uuid = "other"
    else:
        second = LEASE | {"expires_at": 200}
    with patch.object(receiver, "read_lease", side_effect=[LEASE, second]):
        assert receiver.main() == 1
    assert json.loads(capsys.readouterr().out)["result"] == reason


@pytest.mark.parametrize("writable", [None, "directory", "regular", "blob"])
def test_snapshot_checks_each_mount(tmp_path, monkeypatch, writable):
    root = tmp_path / COSMOS_MODEL_SHA
    root.mkdir()
    direct = root / "config.json"
    direct.write_bytes(b"{}")
    blob = tmp_path / "blob"
    blob.write_bytes(b"weights")
    (root / "shard").symlink_to(blob)
    mounts = {root: "directory", direct: "regular", blob: "blob"}

    def statvfs(path):
        return SimpleNamespace(f_flag=0 if mounts[path.resolve()] == writable else os.ST_RDONLY)

    monkeypatch.setattr(receiver.os, "statvfs", statvfs)
    files = receiver._inventory(root)
    if writable is None:
        receiver._check_inputs(root, files)
    else:
        with pytest.raises(RuntimeError, match="writable snapshot mount"):
            receiver._check_inputs(root, files)


@pytest.mark.parametrize("error", [OSError("private path"), NotImplementedError(), AttributeError()])
def test_snapshot_mount_unknown_fails_closed(tmp_path, error):
    with patch.object(receiver.os, "statvfs", side_effect=error):
        with pytest.raises(RuntimeError, match="^snapshot mount unavailable$"):
            receiver._require_readonly(tmp_path, {})


def test_single_gpu_replica_has_bounded_router_queue(monkeypatch):
    import sys
    from unittest.mock import Mock

    fake_ray = Mock()
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    receiver.application({})
    fake_ray.serve.deployment.assert_called_once_with(
        num_replicas=1, max_ongoing_requests=1, max_queued_requests=1,
        ray_actor_options={"num_gpus": 1},
    )
    fake_ray.serve.deployment.return_value.assert_called_once_with(receiver.CosmosWorker)
