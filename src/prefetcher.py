"""Overlap host-to-device copies with GPU compute using a side CUDA stream (A5)."""
import torch



class CudaPrefetcher:
    """Overlap host-to-device copies with GPU computation."""

    def __init__(self, loader, device):
        self.loader = loader
        self.device = torch.device(device)

        if self.device.type != "cuda":
            raise ValueError("CudaPrefetcher requires a CUDA device.")

        self.stream = torch.cuda.Stream(device=self.device)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        loader_iter = iter(self.loader)
        current_stream = torch.cuda.current_stream(self.device)

        def preload():
            try:
                batch = next(loader_iter)
            except StopIteration:
                return None

            with torch.cuda.stream(self.stream):
                return tuple(
                    tensor.to(self.device, non_blocking=True)
                    for tensor in batch
                )

        next_batch = preload()

        while next_batch is not None:
            # Wait until the prefetched batch is ready.
            current_stream.wait_stream(self.stream)

            batch = next_batch

            # Protect tensors from being reused before computation finishes.
            for tensor in batch:
                tensor.record_stream(current_stream)

            # Start copying the next batch while the current one is processed.
            next_batch = preload()

            yield batch
