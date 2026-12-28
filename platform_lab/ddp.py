"""torchrun --standalone --nproc-per-node=2 -m platform_lab.ddp"""

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def main():
    dist.init_process_group("gloo")
    try:
        torch.manual_seed(42 + dist.get_rank())
        model = DistributedDataParallel(torch.nn.Linear(2, 1))
        opt = torch.optim.SGD(model.parameters(), 0.05)
        for _ in range(10):
            x = torch.randn(32, 2)
            opt.zero_grad()
            (model(x) - x.sum(1, keepdim=True)).square().mean().backward()
            opt.step()
        local = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        all_weights = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(all_weights, local)
        for w in all_weights:
            torch.testing.assert_close(w, local)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
