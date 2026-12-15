from orchestrator.gpu_lock import GPULock


def test_gpu_lock_acquire_release(tmp_path):
    lock_file = tmp_path / "gpu.lock"
    lock = GPULock(lock_file, timeout_sec=1)
    lock.acquire()
    lock.release()
    assert lock_file.exists()
