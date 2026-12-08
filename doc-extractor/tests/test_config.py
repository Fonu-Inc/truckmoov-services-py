import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config


def write(path, text):
    path.write_text(text)
    return str(path)


class TestCgroupLimit:
    def test_reads_a_v2_quota(self, tmp_path):
        path = write(tmp_path / "cpu.max", "250000 100000\n")

        assert config.cgroup_cpu_limit(path, "/nonexistent", "/nonexistent") == 2.5

    def test_no_v2_limit_is_not_a_limit(self, tmp_path):
        path = write(tmp_path / "cpu.max", "max 100000\n")

        assert config.cgroup_cpu_limit(path, "/nonexistent", "/nonexistent") is None

    def test_reads_a_v1_quota(self, tmp_path):
        quota = write(tmp_path / "quota", "150000\n")
        period = write(tmp_path / "period", "100000\n")

        assert config.cgroup_cpu_limit("/nonexistent", quota, period) == 1.5

    def test_an_unlimited_v1_quota_is_not_a_limit(self, tmp_path):
        quota = write(tmp_path / "quota", "-1\n")
        period = write(tmp_path / "period", "100000\n")

        assert config.cgroup_cpu_limit("/nonexistent", quota, period) is None

    def test_a_missing_cgroup_is_not_a_limit(self):
        assert config.cgroup_cpu_limit("/nonexistent", "/nonexistent", "/nonexistent") is None

    def test_a_malformed_cgroup_is_not_a_limit(self, tmp_path):
        path = write(tmp_path / "cpu.max", "not a quota\n")

        assert config.cgroup_cpu_limit(path, "/nonexistent", "/nonexistent") is None


class TestCpuThreads:
    def test_an_explicit_override_wins(self, monkeypatch):
        monkeypatch.setenv("OCR_CPU_THREADS", "3")

        assert config.cpu_threads() == 3

    def test_a_bad_override_is_ignored(self, monkeypatch):
        monkeypatch.setenv("OCR_CPU_THREADS", "many")

        assert config.cpu_threads() >= 1

    def test_an_override_of_zero_is_at_least_one_thread(self, monkeypatch):
        monkeypatch.setenv("OCR_CPU_THREADS", "0")

        assert config.cpu_threads() == 1

    def test_without_a_cgroup_limit_every_cpu_is_used(self, monkeypatch):
        monkeypatch.delenv("OCR_CPU_THREADS", raising=False)
        monkeypatch.setattr(config, "cgroup_cpu_limit", lambda: None)
        monkeypatch.setattr(config.os, "cpu_count", lambda: 8)

        assert config.cpu_threads() == 8

    def test_a_fractional_quota_rounds_up_to_three_threads(self, monkeypatch):
        monkeypatch.delenv("OCR_CPU_THREADS", raising=False)
        monkeypatch.setattr(config, "cgroup_cpu_limit", lambda: 2.5)
        monkeypatch.setattr(config.os, "cpu_count", lambda: 64)

        assert config.cpu_threads() == 3

    def test_a_limit_above_the_host_count_is_capped_by_the_host(self, monkeypatch):
        monkeypatch.delenv("OCR_CPU_THREADS", raising=False)
        monkeypatch.setattr(config, "cgroup_cpu_limit", lambda: 32)
        monkeypatch.setattr(config.os, "cpu_count", lambda: 4)

        assert config.cpu_threads() == 4
