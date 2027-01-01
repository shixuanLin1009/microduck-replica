"""GPU, CPU, memory and disk readings."""

import re
import shutil
import subprocess

import psutil
from pydantic import BaseModel

from .config import Config

_GPU_FIELDS = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"


class Gpu(BaseModel):
    index: int
    name: str
    utilization: float | None
    memory_used_mb: float | None
    memory_total_mb: float | None
    temperature_c: float | None
    power_w: float | None


class GpuProcess(BaseModel):
    name: str
    memory_mb: float | None


class SystemStatus(BaseModel):
    gpus: list[Gpu]
    gpu_processes: list[GpuProcess]
    gpu_error: str | None
    cpu_percent: float
    memory_used_gb: float
    memory_total_gb: float
    disk_free_gb: float


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None  # nvidia-smi prints "[N/A]"


def _query(argument: str) -> list[list[str]]:
    result = subprocess.run(
        ["nvidia-smi", argument, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return [[c.strip() for c in line.split(",")] for line in result.stdout.splitlines() if line]


def _program(command: str) -> str:
    """The name alone. nvidia-smi gives the whole command line of some programs."""
    return re.split(r"\s+-", command, maxsplit=1)[0].rsplit("/", 1)[-1]


def read_system(config: Config) -> SystemStatus:
    gpus, processes, error = [], [], None
    try:
        for index, name, *numbers in _query(f"--query-gpu={_GPU_FIELDS}"):
            used, memory, total, temperature, power = map(_number, numbers)
            gpus.append(
                Gpu(
                    index=int(index),
                    name=name,
                    utilization=used,
                    memory_used_mb=memory,
                    memory_total_mb=total,
                    temperature_c=temperature,
                    power_w=power,
                )
            )
        for *name, memory in _query("--query-compute-apps=process_name,used_memory"):
            short = _program(",".join(name))
            processes.append(GpuProcess(name=short, memory_mb=_number(memory)))
    except (OSError, subprocess.SubprocessError, ValueError):
        error = "讀不到 NVIDIA GPU（nvidia-smi 沒有回應）"
    memory = psutil.virtual_memory()
    return SystemStatus(
        gpus=gpus,
        gpu_processes=processes,
        gpu_error=error,
        cpu_percent=psutil.cpu_percent(),
        memory_used_gb=(memory.total - memory.available) / 1e9,
        memory_total_gb=memory.total / 1e9,
        disk_free_gb=shutil.disk_usage(config.server.state_dir).free / 1e9,
    )
