"""CUDA Event计时与权重轮转；样本保留原始采集顺序。"""
import statistics
import subprocess
import torch


def clock():
    result = subprocess.run(['nvidia-smi', '--query-gpu=clocks.sm', '--format=csv,noheader,nounits'],
                            text=True, capture_output=True)
    return int(result.stdout.splitlines()[0]) if result.returncode == 0 else None


class Rotation:
    def __init__(self, tensor):
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        size = tensor.numel() * tensor.element_size()
        count = max(1, min(32, -(-int(1.5 * l2) // size)))
        self.buffers = [tensor] + [tensor.clone() for _ in range(count - 1)]
        self.total_bytes = size * count

    def __getitem__(self, i):
        return self.buffers[i % len(self.buffers)]


def measure(fn, warmup=10, reps=16, trials=9):
    for i in range(warmup):
        fn(i)
    torch.cuda.synchronize()
    before = clock()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(trials):
        start.record()
        for i in range(reps):
            fn(i)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / reps)
    ordered = sorted(samples)
    median = statistics.median(samples)
    p05 = ordered[max(0, int(.05 * len(ordered)) - 1)]
    p95 = ordered[min(len(ordered) - 1, int(.95 * len(ordered)))]
    return {'us': median, 'spread_pct': 100 * (p95 - p05) / median,
            'samples_us': samples, 'clock_before': before, 'clock_after': clock()}
